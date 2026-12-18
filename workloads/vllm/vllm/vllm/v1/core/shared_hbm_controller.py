# SPDX-License-Identifier: Apache-2.0
"""Causal multi-tier control for the synchronous, single-GPU V2 adapter."""

from dataclasses import dataclass, fields
from itertools import chain, islice
from time import monotonic_ns
from weakref import ref

from vllm.v1.core.shared_hbm import K1, TIERS
from vllm.v1.request import RequestStatus


@dataclass(frozen=True)
class CapacityConfig:
    reserve_blocks: int = 128
    hysteresis_blocks: int = 256
    high_steps: int = 2
    low_steps: int = 8
    min_residence_ms: int = 100
    min_restore: int = 26

    def __post_init__(self):
        for field in fields(self):
            n = getattr(self, field.name)
            if type(n) is not int or n < 0:
                raise ValueError(f"invalid {field.name}")
        if min(self.high_steps, self.low_steps, self.min_restore,
               self.hysteresis_blocks) < 1:
            raise ValueError("streaks, hysteresis and restore count must be positive")
        if self.reserve_blocks + self.hysteresis_blocks >= K1:
            raise ValueError("insufficient K1 headroom")


def demand(scheduler):
    """Additional blocks for this step and all visible work in admission slots.

    The V2 adapter has one full-attention group. Count already allocated
    blocks exactly, and conservatively assume no new prefix hits. Do not
    probe the prefix cache, mutate the coordinator or read generation limits.
    """
    budget = scheduler.max_num_scheduled_tokens
    threshold = scheduler.scheduler_config.long_prefill_token_threshold
    room = scheduler.max_num_running_reqs - len(scheduler.running)
    size = scheduler.block_size
    immediate = visible = 0
    waiting = islice(scheduler.waiting, max(room, 0))
    for req in chain(scheduler.running, waiting):
        if req.status not in (RequestStatus.RUNNING, RequestStatus.WAITING,
                              RequestStatus.PREEMPTED):
            continue
        done = req.num_computed_tokens
        end = min(req.num_tokens, scheduler.max_model_len)
        todo = max(0, end - done)
        if not todo:
            continue
        owned = len(scheduler.kv_cache_manager.get_blocks(req.request_id).blocks[0])
        visible += max(0, (end + size - 1) // size - owned)
        if not budget:
            continue
        chunk = min(todo, threshold) if threshold > 0 else todo
        if (req.status != RequestStatus.RUNNING and chunk > budget
                and not scheduler.scheduler_config.enable_chunked_prefill):
            budget = 0
            continue
        chunk = min(chunk, budget)
        budget -= chunk
        immediate += max(0, (done + chunk + size - 1) // size - owned)
    return immediate, visible


class SharedHBMController:
    """One decision at the start of schedule(), before any slot allocation."""

    def __init__(self, core, runtime, config=None):
        s = core.scheduler
        manager = s.kv_cache_manager
        pool = manager.block_pool
        policy = pool.uvm_kv_runtime_policy
        self.upper = runtime.upper
        if (s.shared_hbm_controller is not None or s.shared_hbm_runtime is not runtime
                or core.batch_queue is not None or core._uvm_model_execution_inflight
                or s.scheduler_config.async_scheduling
                or not s.vllm_config.model_config.enforce_eager
                or s.parallel_config.world_size != 1
                or s.parallel_config.data_parallel_size != 1
                or s.vllm_config.speculative_config is not None
                or s.connector is not None or s._uvm_phase_batched
                or manager.num_kv_cache_groups != 1 or s.block_size != 16
                or self.upper not in TIERS[1:] or pool.num_gpu_blocks != self.upper + 1
                or pool.offline_block_queue.num_free_blocks
                or (policy is not None and policy.dynamic_pool_active())):
            raise ValueError("requires an exclusive synchronous V2 engine at its upper capacity")
        self.config = CapacityConfig() if config is None else config
        if not isinstance(self.config, CapacityConfig):
            raise TypeError("expected CapacityConfig")
        self._core = ref(core)
        self.runtime = runtime
        self.last_switch_ns = monotonic_ns()
        self.step = self.high = self.low = self.switches = 0
        self.last_decision = {}
        self.last_transition = None
        s.shared_hbm_controller = self

    def before_schedule(self, scheduler):
        core = self._core()
        if (core is None or scheduler is not core.scheduler
                or core._uvm_model_execution_inflight or core.batch_queue is not None):
            raise RuntimeError("shared HBM requires a quiescent engine")
        pool = scheduler.kv_cache_manager.block_pool
        cfg = self.config
        current = self.runtime.capacity
        tiers = self.runtime.tiers
        index = tiers.index(current)
        free = pool.num_free_gpu_blocks
        if (pool.offline_block_queue.num_free_blocks != self.upper - current
                or not 0 <= free <= current):
            raise RuntimeError("shared HBM capacity and pool disagree")
        live = current - free
        immediate, visible = demand(scheduler)
        projected = live + visible
        high_water = current - cfg.reserve_blocks
        low_water = tiers[index - 1] - cfg.reserve_blocks - cfg.hysteresis_blocks if index else -1
        self.step += 1
        self.high = self.high + 1 if projected >= high_water else 0
        self.low = self.low + 1 if projected <= low_water else 0
        elapsed = (monotonic_ns() - self.last_switch_ns) / 1e6
        decision = dict(
            step=self.step, capacity=current, live=live, free=free,
            waiting=len(scheduler.waiting), next_blocks=immediate,
            visible_blocks=visible, projected=projected, residence_ms=elapsed,
            high_steps=self.high, low_steps=self.low, reason="hold",
        )
        self.last_decision = decision
        emergency = immediate > free and current < self.upper
        if not emergency and elapsed < cfg.min_residence_ms:
            decision["reason"] = "residence"
            return
        if emergency or (current < self.upper and self.high >= cfg.high_steps):
            # Cross several tiers with one suffix release on a sudden burst.
            target = next((t for t in tiers[index + 1:]
                           if t > projected + cfg.reserve_blocks), self.upper)
            reason = "next_step_shortage" if emergency else "high_pressure"
        elif index and self.low >= cfg.low_steps:
            target, reason = tiers[index - 1], "low_pressure"
        else:
            return

        decision.update(reason=reason, target=target)
        # The runtime plans once and checks the actual page yield before
        # isolation. Unknown device/commit failures must stop scheduling.
        result = self.runtime._resize(pool, target, min_restore=cfg.min_restore)
        decision["result"] = result
        if "deferred" in result:
            decision["reason"] = result["deferred"]
            self.low = 0
            return
        self.last_switch_ns = monotonic_ns()
        self.last_transition = decision
        self.switches += 1
        self.high = self.low = 0
