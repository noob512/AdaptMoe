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
