# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm.v1.core import shared_hbm_controller as online
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.shared_hbm import K1, K2, K3, K4
from vllm.v1.request import RequestStatus
from vllm.v1.worker.shared_hbm_runtime import SharedHBMRuntime


class Core:
    batch_queue = None
    _uvm_model_execution_inflight = False


class Owner:
    mask = 0

    def send(self, op, mask):
        self.mask ^= mask
        return {}


def request(n, done=0):
    # No generation limit, arrival time or output length is available.
    return NS(request_id="r", num_tokens=n, num_computed_tokens=done,
              status=RequestStatus.RUNNING if done else RequestStatus.WAITING)


def engine(upper=K4):
    rt = SharedHBMRuntime([range(24)] * 26, upper=upper)
    rt.rows = [NS(pending=0, restored=0)]
    rt.owner = Owner()
    rt.setup = lambda: None
    pool = BlockPool(upper + 1, False, 16)
    core = Core()
    core.scheduler = NS(
        shared_hbm_controller=None, shared_hbm_runtime=rt, waiting=[], running=[],
        max_num_running_reqs=8, max_num_scheduled_tokens=2048, max_model_len=20480,
        block_size=16, connector=None, _uvm_phase_batched=False,
        vllm_config=NS(model_config=NS(enforce_eager=True), speculative_config=None),
        parallel_config=NS(world_size=1, data_parallel_size=1),
        scheduler_config=NS(async_scheduling=False, long_prefill_token_threshold=0,
                            enable_chunked_prefill=True),
        kv_cache_manager=NS(block_pool=pool, num_kv_cache_groups=1,
                            get_blocks=lambda key: NS(blocks=([],))),
    )
    return core, rt, pool


def test_pressure_residence_and_interrupted_streak(monkeypatch):
    now = 0
    monkeypatch.setattr(online, "monotonic_ns", lambda: now)
    core, rt, pool = engine(K2)
    ctl = rt.enable_online(core, online.CapacityConfig(low_steps=2))
    s = core.scheduler
    s.waiting = [request(512)]
    ctl.before_schedule(s)
    ctl.before_schedule(s)
    assert not rt.small and ctl.last_decision["reason"] == "residence"
    now = 100_000_000
    ctl.before_schedule(s)
    assert rt.small and pool.num_free_gpu_blocks == K1
    now += 100_000_000
    s.waiting = [request(18432), request(18432)]
    ctl.before_schedule(s)
    assert ctl.last_decision["next_blocks"] == 128
    assert ctl.last_decision["projected"] == 2304
    s.waiting.pop()
    ctl.before_schedule(s)
    s.waiting.append(request(18432))
    ctl.before_schedule(s)
    assert rt.small
    ctl.before_schedule(s)
    assert not rt.small and ctl.switches == 2 and pool.num_free_gpu_blocks == K2


@pytest.mark.parametrize("upper", [K2, K4])
def test_emergency_grow_before_allocation(monkeypatch, upper):
    monkeypatch.setattr(online, "monotonic_ns", lambda: 100_000_000)
    core, rt, pool = engine(upper)
    ctl = rt.enable_online(core, online.CapacityConfig(low_steps=1))
    ctl.last_switch_ns = 0
    s = core.scheduler
    ctl.before_schedule(s)
    active = pool.get_new_blocks(rt.capacity - 1)
    s.waiting = [request(17)]
    ctl.before_schedule(s)
    assert ctl.last_decision["reason"] == "next_step_shortage"
    assert pool.num_free_gpu_blocks == upper - len(active)
    assert all(b.ref_cnt == 1 for b in active)


def test_real_page_yield_veto_no_queue_changes():
    core, rt, pool = engine()
    ctl = rt.enable_online(core, online.CapacityConfig(
        min_residence_ms=0, low_steps=1, min_restore=175))
    blocks = pool.get_new_blocks(K4)
    pool.free_blocks([b for b in blocks if b.block_id % 7])
    before = pool.snapshot_uvm_dynamic_queues()
    ctl.before_schedule(core.scheduler)
    assert ctl.last_decision["reason"] == "insufficient_experts"
    assert ctl.last_decision["result"]["available"] < 175 * 264
    assert pool.snapshot_uvm_dynamic_queues() == before
    assert not rt.small and not rt.owner.mask and ctl.switches == 0


def test_demand_uses_partial_blocks_and_admission_limit():
    core, _, _ = engine()
    s = core.scheduler
    s.running = [request(17, 16)]
    s.waiting = [request(100), request(18432)]
    s.max_num_running_reqs = 2
    s.max_num_scheduled_tokens = 17
    s.waiting[0].request_id = "new"
    s.kv_cache_manager.get_blocks = lambda key: NS(blocks=([0] if key == "r" else [],))
    assert online.demand(s) == (2, 8)
    s.running[0].num_tokens = 16
    s.running[0].num_computed_tokens = 15
    assert online.demand(s) == (1, 7)


def test_exclusive_control_and_inflight_guard():
    core, rt, pool = engine()
    core.batch_queue = []
    with pytest.raises(ValueError):
        rt.enable_online(core)
    core.batch_queue = None
    ctl = rt.enable_online(core)
    with pytest.raises(RuntimeError):
        rt.resize(pool, K1)
    core._uvm_model_execution_inflight = True
    with pytest.raises(RuntimeError):
        ctl.before_schedule(core.scheduler)
    assert ctl.step == 0 and not rt.small


@pytest.mark.parametrize("params", [dict(reserve_blocks=K1), dict(low_steps=0),
                                   dict(high_steps=0), dict(min_residence_ms=-1)])
def test_config_rejects_invalid_thresholds(params):
    with pytest.raises(ValueError):
        online.CapacityConfig(**params)


def test_k2_pool_and_controller_must_match():
    core, rt, pool = engine(K2)
    assert rt.stride == 76 * 16 and rt.offload == 10
    core.scheduler.kv_cache_manager.block_pool = BlockPool(K4 + 1, False, 16)
    with pytest.raises(ValueError):
        rt.enable_online(core)
    with pytest.raises(ValueError):
        rt.resize(pool, K4)
    assert pool.num_free_gpu_blocks == K2 and not rt.owner.mask
    with pytest.raises(ValueError):
        SharedHBMRuntime([range(24)] * 26, upper=K2, layer_mib=74)


def test_incremental_capacity_and_burst():
    core, rt, pool = engine()
    ctl = rt.enable_online(core, online.CapacityConfig(min_residence_ms=0))
    s = core.scheduler
    for target in (K3, K2, K1):
        for _ in range(8):
            ctl.before_schedule(s)
        assert rt.capacity == pool.num_free_gpu_blocks == target
        assert pool.snapshot_uvm_dynamic_queues()["invariant_ok"]
    first = rt.groups[0]
    s.waiting = [request(16384)] * 5
    ctl.before_schedule(s)
    assert rt.capacity == K1
    ctl.before_schedule(s)
    assert rt.capacity == K3 and rt.groups == [first]
    assert rt.owner.mask == first.pages
    assert pool._shared_offline == first.offline
    s.waiting = [request(16384)] * 7
    for _ in range(2):
        ctl.before_schedule(s)
    assert rt.capacity == pool.num_free_gpu_blocks == K4
    assert not rt.owner.mask and pool.snapshot_uvm_dynamic_queues()["invariant_ok"]


def test_fragmented_groups_do_not_cover_kept_ids():
    _, rt, pool = engine()
    blocks = pool.get_new_blocks(K4)
    keep = blocks[::19]
    pool.free_blocks([b for b in blocks if (b.block_id - 1) % 19])
    for target in (K3, K2, K1, K2, K1, K3, K4):
        rt.resize(pool, target)
        mask = rt.owner.mask
        used = 0
        for i in range(26):
            used |= (mask >> (i * rt.stride)) & ((1 << rt.stride) - 1)
        for i in range(K4 + 1):
            if i not in pool._shared_offline:
                assert not (used >> (18 * i // 64)) & 1
                assert not (used >> ((18 * i + 17) // 64)) & 1
        assert all(b.ref_cnt and b.block_id not in pool._shared_offline for b in keep)
        assert pool.num_free_gpu_blocks + len(keep) == target
        assert pool.snapshot_uvm_dynamic_queues()["invariant_ok"]
