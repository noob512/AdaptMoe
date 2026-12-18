# SPDX-License-Identifier: Apache-2.0
"""Single scheduler, quiesced shared HBM pool. IDs remain stable across moves."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


K1, K2, K3, K4 = 2155, 4313, 6471, 8629
TIERS = (K1, K2, K3, K4)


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
    owned_pages: int = 0,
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
    previous = pool._shared_offline
    if pool.offline_block_queue.num_free_blocks != len(previous):
        raise RuntimeError("unexpected offline blocks")
    # Keep runs as (length, exclusive end), preserving the original
    # longest-first, higher-ID-first tie break without a tuple per free ID.
    remaining = pool.num_gpu_blocks - 1 - target - len(previous)
    if remaining < 0:
        raise ValueError("cannot grow with a reclaim plan")
    runs = []
    length = 0
    for block in pool.blocks:
        if (
            not block.is_null
            and not block.ref_cnt
            and block.free_queue_kind in ("gpu", "backup")
        ):
            length += 1
        elif length:
            runs.append((length, block.block_id))
            length = 0
    if length:
        runs.append((length, pool.num_gpu_blocks))
    runs.sort(reverse=True)

    # A whole page is safe iff it lies inside a retired run or the
    # unused tail. Join a retired suffix to the tail before rounding.
    tail = (pool.num_gpu_blocks * block_bytes + page_bytes - 1) // page_bytes
    safe = (1 << layer_pages) - (1 << tail)
    retired = []
    for length, end in runs:
        if not remaining:
            break
        take = min(length, remaining)
        start = end - take
        retired.extend(range(start, end))
        remaining -= take
        lo = (start * block_bytes + page_bytes - 1) // page_bytes
        hi = layer_pages if end == pool.num_gpu_blocks else end * block_bytes // page_bytes
        if hi > lo:
            safe |= (1 << hi) - (1 << lo)
    if remaining:
        raise BufferError("live requests exceed target")
    if previous:
        # Adjacent groups may share boundary leaves. A newly safe leaf
        # belongs to the newest group and is returned before its older peer.
        safe = (1 << layer_pages) - 1
        for i in set(range(pool.num_gpu_blocks)).difference(previous, retired):
            lo = i * block_bytes // page_bytes
            hi = ((i + 1) * block_bytes + page_bytes - 1) // page_bytes
            safe &= ~(((1 << (hi - lo)) - 1) << lo)
    mask = sum(safe << (k * layer_pages) for k in range(layers))
    if owned_pages & ~mask:
        raise RuntimeError("a retained KV ID overlaps expert pages")
    mask &= ~owned_pages
    available = mask.bit_count()
    experts = min(max_restore, available // expert_pages)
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
    return Reclaim(frozenset(retired), mask, experts, available)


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
