# SPDX-License-Identifier: Apache-2.0
import random

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.shared_hbm import plan_reclaim


def plan(pool, target, extra=0):
    return plan_reclaim(
        pool,
        target,
        block_bytes=18,
        page_bytes=64,
        layer_pages=(pool.num_gpu_blocks * 18 + 63) // 64 + extra,
        layers=3,
        expert_pages=5,
        max_restore=100,
    )


def test_sparse_with_cache():
    pool = BlockPool(201, True, 16)
    blocks = pool.get_new_blocks(200)
    keep = blocks[::3]
    pool.free_blocks([b for b in blocks if b not in keep])
    reclaim = plan(pool, 100)
    assert len(reclaim.offline) == 100
    assert reclaim.experts < plan(pool, 100, 20).experts
    retired = pool.blocks[min(reclaim.offline)]
    h = BlockHash(b"prefix")
    key = make_block_hash_with_group_id(h, 0)
    retired.block_hash = key
    pool.cached_block_hash_to_block.insert(key, retired)
    pool.isolate_shared_hbm(reclaim.offline)
    assert pool.get_cached_block(h, [0]) is None
    with pytest.raises(RuntimeError):
        pool.touch(([retired],))
    assert pool.get_usage() == pytest.approx(len(keep) / 100)
    allocated = pool.get_new_blocks(100 - len(keep))
    assert not reclaim.offline.intersection(b.block_id for b in allocated)
    pool.free_blocks(keep + allocated)
    assert pool.get_num_free_blocks() == 100
    pool.publish_shared_hbm()
    assert pool.get_num_free_blocks() == 200
    assert pool.get_cached_block(h, [0]) is None


def test_reject_stale():
    pool = BlockPool(101, False, 16)
    reclaim = plan(pool, 20)
    pool.get_new_blocks(30)
    with pytest.raises(BufferError):
        pool.isolate_shared_hbm(reclaim.offline)
    with pytest.raises(BufferError):
        plan(pool, 20)
    assert pool.get_num_free_blocks() == 70
    assert pool.offline_block_queue.num_free_blocks == 0


@pytest.mark.parametrize("seed", range(15))
def test_no_shared_leaf(seed):
    pool = BlockPool(257, False, 16)
    live = pool.get_new_blocks(256)
    pool.free_blocks(random.Random(seed).sample(live, 156))
    r = plan(pool, 128)
    assert r.pages.bit_count() == r.experts * 5
    for i in range(257):
        if i in r.offline:
            assert pool.blocks[i].ref_cnt == 0 and i > 0
            continue
        for page in range(i * 18 // 64, ((i + 1) * 18 + 63) // 64):
            for layer in range(3):
                assert not (r.pages >> (layer * 73 + page)) & 1


@pytest.mark.parametrize("block_bytes,page_bytes", [(18, 64), (64, 64), (85, 16)])
def test_reclaim_exact_bitmap(block_bytes, page_bytes):
    # Reference calculation by subtracting all retained blocks, including
    # the null ID. Check both a partial last page and whole slack pages.
    for seed in range(35):
        rng = random.Random(seed)
        size = rng.randrange(2, 120)
        target = rng.randrange(size)
        pool = BlockPool(size, False, 16)
        blocks = pool.get_new_blocks(size - 1)
        live = rng.randrange(target + 1)
        pool.free_blocks(rng.sample(blocks, size - 1 - live))
        stride = (size * block_bytes + page_bytes - 1) // page_bytes + seed % 3
        result = plan_reclaim(
            pool, target, block_bytes=block_bytes, page_bytes=page_bytes,
            layer_pages=stride, layers=3, expert_pages=5, max_restore=seed,
        )
        assert len(result.offline) == size - 1 - target
        safe = set(range(stride))
        for b in pool.blocks:
            if b.block_id in result.offline:
                assert not b.is_null and not b.ref_cnt
                continue
            lo = b.block_id * block_bytes // page_bytes
            hi = ((b.block_id + 1) * block_bytes + page_bytes - 1) // page_bytes
            safe.difference_update(range(lo, hi))
        available = [i * stride + p for i in range(3) for p in sorted(safe)]
        keep = min(len(available) // 5, seed) * 5
        assert result.available == len(available)
        assert result.pages == sum(1 << p for p in available[len(available) - keep :])


def test_bulk_offline_queue_order_and_conservation():
    rng = random.Random(2026)
    pool = BlockPool(201, False, 16)
    blocks = pool.get_new_blocks(200)
    rng.shuffle(blocks)
    pool.free_blocks(blocks)
    backup = pool.free_block_queue.popleft_n(40)
    for b in backup:
        b.free_queue_kind = "backup"
    pool.backup_block_queue.append_n(backup)
    for count in (0, 1, 100, 189, 200, 100):
        before = pool.snapshot_uvm_dynamic_queues()
        offline = frozenset(rng.sample(range(1, 201), count))
        pool.isolate_shared_hbm(offline)
        mid = pool.snapshot_uvm_dynamic_queues()
        assert mid["invariant_ok"]
        assert mid["cpu_offline_block_ids"] == sorted(offline)
        for key in ("gpu_free_block_ids", "gpu_backup_block_ids"):
            assert mid[key] == [i for i in before[key] if i not in offline]
        pool.publish_shared_hbm()
        after = pool.snapshot_uvm_dynamic_queues()
        assert after["invariant_ok"]
        assert after["gpu_free_block_ids"] == sorted(offline) + mid["gpu_free_block_ids"]
        assert after["gpu_backup_block_ids"] == mid["gpu_backup_block_ids"]
        assert not after["cpu_offline_block_ids"]


def test_publish_stale_is_atomic():
    pool = BlockPool(33, False, 16)
    pool.isolate_shared_hbm(frozenset(range(1, 27)))
    pool.blocks[26].ref_cnt = 1
    with pytest.raises(RuntimeError):
        pool.publish_shared_hbm()
    pool.blocks[26].ref_cnt = 0
    assert pool.snapshot_uvm_dynamic_queues()["invariant_ok"]
    pool.publish_shared_hbm()
    assert pool.get_num_free_blocks() == 32
