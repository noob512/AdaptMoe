# SPDX-License-Identifier: Apache-2.0
"""Single scheduler, quiesced shared HBM pool. IDs remain stable across moves."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import groupby


@dataclass(frozen=True)
class Reclaim:
    offline: frozenset[int]
    pages: int
    experts: int
    available: int


def plan_reclaim(
    pool,
    target: int,
    *,
    block_bytes: int,
    page_bytes: int,
    layer_pages: int,
    layers: int,
    expert_pages: int,
    max_restore: int,
) -> Reclaim:
    """Retire long free runs first. Reserve every leaf touched by a kept ID."""
    if (
        min(block_bytes, page_bytes, layer_pages, layers, expert_pages) <= 0
        or max_restore < 0
    ):
        raise ValueError("invalid geometry")
    if (
        not 0 <= target < pool.num_gpu_blocks
        or pool.num_gpu_blocks * block_bytes > layer_pages * page_bytes
    ):
        raise ValueError("invalid KV target or arena")
    if pool.offline_block_queue.num_free_blocks:
        raise RuntimeError("expand before replanning")
    count = pool.num_gpu_blocks - 1 - target
    free = (
        b.block_id
        for b in pool.blocks
        if not b.is_null and b.ref_cnt == 0 and b.free_queue_kind in ("gpu", "backup")
    )
    runs = [
        list(g) for _, g in groupby(enumerate(free), lambda item: item[1] - item[0])
    ]
    runs.sort(key=lambda run: (len(run), run[-1][1]), reverse=True)
    retire = set()
    for run in runs:
        if len(retire) == count:
            break
        retire.update(i for _, i in run[-(count - len(retire)) :])
    if len(retire) != count:
        raise BufferError("live requests exceed target")
    safe = (1 << layer_pages) - 1
    for i in range(pool.num_gpu_blocks):
        if i in retire:
            continue
        start = i * block_bytes // page_bytes
        end = ((i + 1) * block_bytes + page_bytes - 1) // page_bytes
        safe &= ~(((1 << (end - start)) - 1) << start)
    available = safe.bit_count() * layers
    experts = min(max_restore, available // expert_pages)
    # Select complete experts across the global pool, including layer slack.
    mask = sum(safe << (k * layer_pages) for k in range(layers))
    drop = available - experts * expert_pages
    if experts == 0:
        mask = 0
    elif drop:
        lo, hi = 0, mask.bit_length()
        while lo < hi:
            mid = (lo + hi) // 2
            if (mask & ((1 << mid) - 1)).bit_count() < drop:
                lo = mid + 1
            else:
                hi = mid
        mask = (mask >> lo) << lo
    return Reclaim(frozenset(retire), mask, experts, available)


# Local to the initializing synchronous engine. Never overrides other engines.
allocator: ContextVar[Callable | None] = ContextVar(
    "shared_hbm_allocator", default=None
)


@contextmanager
def shared_allocator(callback: Callable):
    token = allocator.set(callback)
    try:
        yield
    finally:
        allocator.reset(token)
