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
from vllm.v1.core.shared_hbm import plan_reclaim

K1, K4 = 2155, 8629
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


class Layer:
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

    def tables(self, scratch, permanent):
        self.dest = permanent
        self.pending = len(permanent)
        self.restored = 0
        self.scratch = scratch
        self.tables_by_mode = {}
        for n in {0, self.pending}:
            for copy in (False, True):
                table = [[0] * 64 for _ in range(2)]
                for j, i in enumerate(self.hot):
                    for w in range(2):
                        table[w][i] = (
                            self.views[w].data_ptr()
                            + j * (GATE if w == 0 else WIDTH - GATE) * 2
                        )
                for j, i in enumerate(self.cold):
                    split = len(self.cold) - n
                    if j >= split:
                        base = permanent.data_ptr() + (j - split) * WIDTH * 2
                    else:
                        base = (
                            scratch.data_ptr() if copy else self.uva
                        ) + j * WIDTH * 2
                    table[0][i] = base
                    table[1][i] = base + GATE * 2
                self.tables_by_mode[n, copy] = tuple(
                    torch.tensor(x, dtype=torch.int64, device="cuda") for x in table
                )

    def forward(self, hidden_states):
        x = hidden_states.view(-1, 2048)
        mlp = self.mlp
        copy = x.shape[0] >= 256
        # The next Copy writes the warmer suffix straight to the packed VA.
        # All copies and consumers are ordered on the serving stream.
        if copy:
            cut = len(self.cold) - self.pending
            self.scratch[:cut].copy_(self.host[:cut], non_blocking=True)
            if self.pending != self.restored:
                self.dest.copy_(self.host[cut:], non_blocking=True)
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
    Reserve (K4 + 1) * BLOCK * 27 bytes for KV with a token block size of 16.
    Call resize(pool, K1 or K4) only between completed scheduler steps.
    Shut down the engine before leaving the runtime context.
    """

    def __init__(self, cold_order, *, layer_mib=152, budget_mib=25400, cold=None):
        super().__init__()
        self.rows = []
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
            152 * 16 <= self.stride <= 196 * 16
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
        self.small = False
        self.cache = {}

    def allocate(self, runner, config):
        rows = runner.get_model().model.layers
        if len(rows) != LAYERS + 1 or self.rows or config.num_blocks != K4 + 1:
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
        self.setup(0)
        kv = raw.view(LAYERS, -1)
        out = {}
        for spec in config.kv_cache_tensors:
            if len(spec.shared_by) != 1 or spec.size != (K4 + 1) * BLOCK:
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

    def setup(self, total):
        # Cache only stable address tables. Content readiness is reset per MOVE.
        if total in self.cache:
            for row, (tables, dest) in zip(self.rows, self.cache[total], strict=True):
                row.tables_by_mode = tables
                row.dest = dest
                row.pending = len(dest)
                row.restored = 0
            return
        pos = 0
        for i, row in enumerate(self.rows):
            n = total // LAYERS + int(i < total % LAYERS)
            row.tables(self.scratch, self.exp[pos : pos + n * WIDTH].view(n, WIDTH))
            pos += n * WIDTH
        assert pos == total * WIDTH
        self.cache[total] = [(row.tables_by_mode, row.dest) for row in self.rows]

    def resize(self, pool, target):
        start = perf_counter_ns()
        # The scheduler excludes launches through publication. Pack.send
        # drains device 0 under the session lock just before each MOVE.
        if pool.num_gpu_blocks != K4 + 1 or target != (K4 if self.small else K1):
            raise ValueError("unexpected pool or transition")
        live = [b.block_id for b in pool.blocks if b.ref_cnt]
        data = {"target": target, "live": len(live), "high": sum(i > K1 for i in live)}
        if target == K1:
            plan = plan_reclaim(
                pool,
                target,
                block_bytes=BLOCK,
                page_bytes=PAGE,
                layer_pages=self.stride,
                layers=LAYERS,
                expert_pages=EXPERT,
                max_restore=self.offload * LAYERS,
            )
            pool.isolate_shared_hbm(plan.offline)
            data.update(available=plan.available, experts=plan.experts)
            try:
                if plan.pages:
                    data.update(self.owner.send(MOVE, plan.pages))
                else:
                    torch.cuda.synchronize(0)
            except RolledBack:
                # No consumer wrote data. Restore queue access only after
                # confirming the old hardware mappings.
                self.owner.send(QUERY)
                pool.publish_shared_hbm()
                raise
            cached = plan.experts in self.cache
            self.setup(plan.experts)
            if not cached:
                # Only first use builds fresh device address tables.
                torch.cuda.synchronize(0)
        else:
            if self.owner.mask:
                data.update(self.owner.send(MOVE, self.owner.mask))
            else:
                torch.cuda.synchronize(0)
            self.setup(0)
            pool.publish_shared_hbm()
        self.small = not self.small
        data["transaction_ms"] = (perf_counter_ns() - start) / 1e6
        assert pool.get_num_free_blocks() + len(live) == target
        return data
