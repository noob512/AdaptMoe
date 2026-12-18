# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V2-Lite BF16 Eager adapter for one synchronous vLLM engine."""

import ctypes as ct
import re
from contextlib import ExitStack
from time import perf_counter_ns

import torch

from vllm.device_allocator.uvm_ownership import (
    LAYERS,
    MOVE,
    PAGE,
    QUERY,
    RolledBack,
    arena,
)
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl
from vllm.v1.core.shared_hbm import K1, K4, TIERS, Reclaim, plan_reclaim

BLOCK = 18432
EXPERT = 264
BF = torch.bfloat16
WIDTH = EXPERT * PAGE // 2
GATE = 2816 * 2048


def host_device_pointer(t):
    ptr = ct.c_void_p()
    rt = ct.CDLL("libcudart.so.12")
    if not t.is_pinned() or rt.cudaHostGetDevicePointer(
        ct.byref(ptr), ct.c_void_p(t.data_ptr()), 0
    ):
        raise RuntimeError("CPU weight is not CUDA accessible")
    return ptr.value


class _LayerRestore:
    """Single producer. Publish complete layers only at a forward boundary."""

    def __init__(self, rows, batch_layers):
        self.rows = rows
        self.batch_layers = batch_layers
        self.stream = torch.cuda.Stream(device=0)
        self.event = torch.cuda.Event()
        self.stop = self.begin = self.end = 0
        self.batches = 0

    def start(self):
        self.work = [row for row in self.rows if row.pending > row.restored]
        self.stop = len(self.work)
        self.begin = self.end = self.batches = 0
        self._enqueue()

    def _enqueue(self):
        if self.begin >= self.stop:
            return
        self.end = min(self.begin + self.batch_layers, self.stop)
        with torch.cuda.stream(self.stream):
            for i in range(self.begin, self.end):
                self.work[i].restore_weights()
            self.event.record(self.stream)
        self.batches += 1

    def advance(self, copy):
        if self.begin == self.end:
            return
        if copy:
            # Join just the outstanding writes. The normal Copy path handles
            # the unsubmitted suffix on this same serving stream.
            torch.cuda.current_stream(0).wait_event(self.event)
        elif not self.event.query():
            return
        for i in range(self.begin, self.end):
            row = self.work[i]
            row.restored = row.pending
        self.begin = self.end
        if not copy:
            self._enqueue()

    def drain(self):
        # Never let a DMA outlive the packed VA, including on exceptions.
        self.stream.synchronize()


class Layer:
    recovery = None

    def __init__(self, mlp, cold):
        e = mlp.experts
        a, b = e.w13_weight, e.w2_weight
        if (
            a.shape != (64, 2816, 2048)
            or b.shape != (64, 2048, 1408)
            or a.dtype != BF
            or b.dtype != BF
        ):
            raise ValueError("expected native DeepSeek BF16 weights")
        self.cold = cold
        self.hot = sorted(set(range(64)) - set(cold))
        self.host = torch.empty((len(cold), WIDTH), dtype=BF, pin_memory=True)
        self.host[:, :GATE].copy_(a[cold].flatten(1))
        self.host[:, GATE:].copy_(b[cold].flatten(1))
        self.uva = host_device_pointer(self.host)
        self.repack = (a[self.hot].cpu(), b[self.hot].cpu())
        self.mlp = mlp
        e.w13_weight = None
        e.w2_weight = None

    def load_hot(self):
        e = self.mlp.experts
        e.w13_weight = torch.nn.Parameter(self.repack[0].cuda(), requires_grad=False)
        e.w2_weight = torch.nn.Parameter(self.repack[1].cuda(), requires_grad=False)
        del self.repack
        self.views = (
            e.w13_weight[:1].expand(64, -1, -1),
            e.w2_weight[:1].expand(64, -1, -1),
        )
        self.restored = 0
        self.pending = 0

    def tables(self, scratch, spans):
        # Spans are ordered warmest first. Each span holds a contiguous
        # cold-list slice in ascending order, suitable for one H2D.
        self.scratch = scratch
        self.spans = spans
        self.pending = sum(len(t) for t in spans)
        self.restored = min(self.restored, self.pending)
        self._tables = getattr(self, "_tables", {})
        self.tables_by_mode = {}
        slots = []
        for span in spans:
            slots.extend(span.data_ptr() + i * WIDTH * 2
                         for i in reversed(range(len(span))))
        for n in {self.restored, self.pending}:
            for copy in (False, True):
                key = (tuple(slots[:n]), copy)
                if key not in self._tables:
                    self._tables[key] = self._build_table(slots[:n], copy)
                self.tables_by_mode[n, copy] = self._tables[key]

    def _build_table(self, slots, copy):
        table = [[0] * 64 for _ in range(2)]
        for j, i in enumerate(self.hot):
            for w in range(2):
                table[w][i] = (
                    self.views[w].data_ptr()
                    + j * (GATE if w == 0 else WIDTH - GATE) * 2
                )
        for j, i in enumerate(self.cold):
            rank = len(self.cold) - j - 1
            if rank < len(slots):
                base = slots[rank]
            else:
                base = (self.scratch.data_ptr() if copy else self.uva) + j * WIDTH * 2
            table[0][i] = base
            table[1][i] = base + GATE * 2
        return tuple(torch.tensor(x, dtype=torch.int64, device="cuda") for x in table)

    @property
    def dest(self):
        """Compatibility view for the original single-group configuration."""
        if len(self.spans) > 1:
            raise ValueError("multiple destinations: use spans")
        return self.spans[0] if self.spans else self.scratch[:0]

    def restore_weights(self):
        offset = 0
        for dest in self.spans:
            end = offset + len(dest)
            missing = end - max(offset, self.restored)
            if missing > 0:
                start = len(self.host) - end
                dest[:missing].copy_(self.host[start:start + missing], non_blocking=True)
            offset = end

    def forward(self, hidden_states):
        x = hidden_states.view(-1, 2048)
        mlp = self.mlp
        copy = x.shape[0] >= 256
        # Only the first layer advances background work, once per forward.
        if self.recovery is not None:
            self.recovery.advance(copy)
        if copy:
            cut = len(self.cold) - self.pending
            self.scratch[:cut].copy_(self.host[:cut], non_blocking=True)
            if self.pending != self.restored:
                self.restore_weights()
                self.restored = self.pending
        logits, _ = mlp.gate(x)
        weights, ids, _ = mlp.experts.select_experts(
            hidden_states=x, router_logits=logits
        )
        y = fused_experts_impl(
            x,
            *self.views,
            weights,
            ids,
            shared_addresses=self.tables_by_mode[self.restored, copy],
        )
        y *= mlp.routed_scaling_factor
        y += mlp.shared_experts(x)
        return y.view_as(hidden_states)


class SharedHBMRuntime(ExitStack):
    """DeepSeek-V2-Lite BF16, synchronous Eager, single GPU and serving stream.

    Pass 26 lists of logical expert IDs, coldest first. During engine
    construction use shared_allocator(runtime.allocate) from v1.core.shared_hbm.
    Reserve (runtime.upper + 1) * BLOCK * 27 bytes for KV with a token block size of 16.
    Use enable_online(core) once or resize manually between scheduler steps.
    Shut down the engine before leaving the runtime context.
    """

    def __init__(
        self, cold_order, *, upper=K4, layer_mib=None, budget_mib=25400, cold=None,
        restore_mode="async", restore_batch_layers=4,
    ):
        super().__init__()
        if restore_mode not in ("copy", "sync", "async"):
            raise ValueError("restore_mode must be copy, sync or async")
        if type(restore_batch_layers) is not int or not 1 <= restore_batch_layers <= LAYERS:
            raise ValueError("restore_batch_layers must be in [1, 26]")
        self.restore_mode = restore_mode
        self.restore_batch_layers = restore_batch_layers
        self._recovery = None
        self.rows = []
        if type(upper) is not int or upper not in TIERS[1:]:
            raise ValueError("expected K2, K3 or K4 upper capacity")
        self.upper = upper
        unit = 2 << 20
        minimum_mib = ((upper + 1) * BLOCK + unit - 1) // unit * 2
        if layer_mib is None:
            layer_mib = minimum_mib
        self.stride = int(layer_mib) * 16
        # Account for the shared pool, retained experts and one scratch layer.
        # Non-routed weights, dense KV, allocator overhead and workspace are separate.
        budget = int(budget_mib) << 20
        deficit = (self.stride + 64 * EXPERT) * LAYERS * PAGE - budget
        saving = (LAYERS - 1) * EXPERT * PAGE
        minimum = max(1, (deficit + saving - 1) // saving)
        self.offload = minimum if cold is None else int(cold)
        if self.offload < minimum:
            raise MemoryError("cold plan exceeds shared budget")
        if not (
            minimum_mib * 16 <= self.stride <= 196 * 16
            and self.stride % 32 == 0
            and 1 <= self.offload <= 24
        ):
            raise ValueError("unsupported geometry")
        self.cold_order = [list(row[: self.offload]) for row in cold_order]
        if len(self.cold_order) != LAYERS or any(
            len(set(row)) != self.offload or not set(row) <= set(range(64))
            for row in self.cold_order
        ):
            raise ValueError("expected distinct calibrated expert IDs for every layer")
        self.tiers = TIERS[:TIERS.index(upper) + 1]
        self.groups: list[Reclaim] = []

    @property
    def capacity(self):
        return self.tiers[-1 - len(self.groups)]

    @property
    def small(self):
        return self.capacity == K1

    def allocate(self, runner, config):
        rows = runner.get_model().model.layers
        if len(rows) != LAYERS + 1 or self.rows or config.num_blocks != self.upper + 1:
            raise ValueError("unexpected model, cache capacity or repeated allocation")
        order = self.cold_order
        for i in range(26):
            mlp = rows[i + 1].mlp
            obj = Layer(mlp, order[i])
            self.rows.append(obj)
            mlp.forward = obj.forward
        torch.cuda.empty_cache()
        for obj in self.rows:
            obj.load_hot()
        self.scratch = torch.empty((self.offload, WIDTH), dtype=BF, device="cuda")
        self.owner, raw, exp = self.enter_context(arena(self.stride * LAYERS))
        self.exp = exp.view(BF)
        self.setup()
        kv = raw.view(LAYERS, -1)
        out = {}
        for spec in config.kv_cache_tensors:
            if len(spec.shared_by) != 1 or spec.size != (self.upper + 1) * BLOCK:
                raise ValueError("unsupported KV tensor geometry")
            key = spec.shared_by[0]
            i = int(re.search(r"layers\.(\d+)\.", key)[1])
            out[key] = (
                kv[i - 1, : spec.size].view(torch.int8).zero_()
                if i
                else torch.zeros(spec.size, dtype=torch.int8, device="cuda")
            )
        assert len(out) == 27
        return out

    def setup(self):
        # Split cumulative counts evenly. The previous slices remain at
        # exactly the same addresses when appending/removing a group.
        spans = [[] for _ in self.rows]
        total = pos = 0
        for group in self.groups:
            for i in range(LAYERS):
                n = ((total + group.experts + LAYERS - 1 - i) // LAYERS
                     - (total + LAYERS - 1 - i) // LAYERS)
                if n:
                    spans[i].append(self.exp[pos:pos + n * WIDTH].view(n, WIDTH))
                    pos += n * WIDTH
            total += group.experts
        assert pos == total * WIDTH
        for row, parts in zip(self.rows, spans, strict=True):
            row.tables(self.scratch, parts)

    def _start_restore(self):
        if self.restore_mode == "sync":
            for row in self.rows:
                row.restore_weights()
            torch.cuda.current_stream(0).synchronize()
            for row in self.rows:
                row.restored = row.pending
        elif self.restore_mode == "async":
            if self._recovery is None:
                self._recovery = _LayerRestore(self.rows, self.restore_batch_layers)
                # Registered after arena(), so cleanup drains before DESTROY.
                self.callback(self._recovery.drain)
            self._recovery.start()
            self.rows[0].recovery = self._recovery

    def enable_online(self, core, config=None):
        """Attach once to this runtime's synchronous EngineCore before serving."""
        from vllm.v1.core.shared_hbm_controller import SharedHBMController

        if not self.rows or self.groups or self.owner.mask:
            raise RuntimeError("attach after upper capacity initialization")
        if getattr(self, "_online", None) is not None:
            raise RuntimeError("runtime already controlled")
        controller = SharedHBMController(core, self, config)
        self._online = controller
        return controller

    def resize(self, pool, target, *, min_restore=0):
        """Manual entry point. Online scheduling owns all moves after attachment."""
        if getattr(self, "_online", None) is not None:
            raise RuntimeError("online controller owns shared HBM")
        # Manual requests may also walk multiple shrink steps. Each step
        # is a complete transaction, as for individual controller decisions.
        if target not in self.tiers:
            raise ValueError("invalid capacity")
        if target < self.capacity and self.tiers.index(self.capacity) - self.tiers.index(target) > 1:
            if sum(bool(b.ref_cnt) for b in pool.blocks) > target:
                raise BufferError("live requests exceed target")
            moves = []
            while self.capacity > target:
                step = self.tiers[self.tiers.index(self.capacity) - 1]
                result = self._resize(pool, step, min_restore=min_restore)
                moves.append(result)
                if "deferred" in result:
                    break
            return dict(target=target, capacity=self.capacity, moves=moves,
                        experts=sum(g.experts for g in self.groups),
                        transaction_ms=sum(m["transaction_ms"] for m in moves))
        return self._resize(pool, target, min_restore=min_restore)

    def _resize(self, pool, target, *, min_restore=0):
        start = perf_counter_ns()
        current = self.capacity
        if (pool.num_gpu_blocks != self.upper + 1 or target not in self.tiers
                or target == current or self.tiers.index(current) - self.tiers.index(target) > 1):
            raise ValueError("unexpected pool or transition")
        if (self.owner.mask != sum(g.pages for g in self.groups)
                or pool._shared_offline != frozenset().union(*(g.offline for g in self.groups))):
            raise RuntimeError("ownership and block pool disagree")
        live = [b.block_id for b in pool.blocks if b.ref_cnt]
        data = {"target": target, "live": len(live), "high": sum(i > target for i in live)}
        shrink = target < current
        if shrink:
            plan = plan_reclaim(
                pool, target, block_bytes=BLOCK, page_bytes=PAGE,
                layer_pages=self.stride, layers=LAYERS, expert_pages=EXPERT,
                max_restore=self.offload * LAYERS - sum(g.experts for g in self.groups),
                owned_pages=self.owner.mask,
            )
            data.update(available=plan.available, experts=plan.experts)
            if plan.experts < min_restore:
                data["deferred"] = "insufficient_experts"
                return data
            delta, ids = plan.pages, plan.offline
            pool.isolate_shared_hbm(ids)
        else:
            keep = self.tiers.index(self.upper) - self.tiers.index(target)
            removed = self.groups[keep:]
            delta = sum(g.pages for g in removed)
            ids = frozenset().union(*(g.offline for g in removed))
            data.update(released=sum(g.experts for g in removed))
        try:
            # The device fence in send also finishes the outstanding H2D.
            if delta:
                data.update(self.owner.send(MOVE, delta))
            else:
                torch.cuda.synchronize(0)
        except RolledBack:
            self.owner.send(QUERY)
            if shrink:
                pool.publish_shared_hbm(ids)
            raise

        if self._recovery is not None:
            self.rows[0].recovery = None
            # Only publish previously submitted work. No new DMA may
            # launch against the old layout after the ownership commit.
            self._recovery.advance(True)
        if shrink:
            self.groups.append(plan)
        else:
            del self.groups[keep:]
        self.setup()
        if not shrink:
            pool.publish_shared_hbm(ids)
        data.update(restore_mode=self.restore_mode, changed_pages=delta.bit_count(),
                    total_experts=sum(g.experts for g in self.groups))
        if self.restore_mode != "copy" and any(r.pending > r.restored for r in self.rows):
            restore_start = perf_counter_ns()
            self._start_restore()
            data["restore_start_ms"] = (perf_counter_ns() - restore_start) / 1e6
        data["transaction_ms"] = (perf_counter_ns() - start) / 1e6
        assert pool.get_num_free_blocks() + len(live) == self.capacity == target
        return data
