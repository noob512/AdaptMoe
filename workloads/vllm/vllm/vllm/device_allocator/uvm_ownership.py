# SPDX-License-Identifier: Apache-2.0
"""Stable KV addresses, a packed expert VA and one atomic ioctl for all layers."""

import ctypes as ct
from contextlib import contextmanager
from time import perf_counter_ns

import torch

from vllm.device_allocator import uvm
from vllm.device_allocator import uvm_static_alias as sa

LIMIT = 81920
LAYERS = 26
PAGE = 65536
PREPARE, MOVE, QUERY = 1, 2, 3


class Request(ct.Structure):
    _fields_ = [
        ("version", ct.c_uint32),
        ("size", ct.c_uint32),
        ("session", ct.c_uint64),
        ("generation", ct.c_uint64),
        ("operation", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("old", ct.c_uint32),
        ("new", ct.c_uint32),
        ("mask", ct.c_uint64 * 64),
        ("wall_ns", ct.c_uint64),
        ("count", ct.c_uint32),
        ("changed", ct.c_uint32),
        ("batches", ct.c_uint32),
        ("rolled_back", ct.c_uint32),
        ("poisoned", ct.c_uint32),
        ("status", ct.c_uint32),
    ]


class Packed(ct.Structure):
    _fields_ = [
        ("req", Request),
        ("mask", ct.c_uint64 * (LIMIT // 64)),
        ("status", ct.c_uint32),
    ]


# UVM_PACK_PROFILE_V1 occupies the otherwise unused inner request mask.
_PROFILE_FIELDS = (
    "version lock_ns bitmap_ns permute_ns resolve_ns tracker_ns pte_build_ns "
    "push_submit_ns push_wait_ns metadata_ns commit_ns stats_ns pushes waits "
    "tlb_all tlb_va va_blocks pte_runs va_runs tracker_calls gpu_control_ns "
    "gpu_tlb_ns gpu_tlb_count"
).split()


def unpack_profile(request):
    if request.mask[0] != 1:
        raise RuntimeError("unsupported UVM ownership profile version")
    return dict(zip(_PROFILE_FIELDS, request.mask[: len(_PROFILE_FIELDS)], strict=True))


class RolledBack(RuntimeError):
    pass


class Pack:
    """One sealed session. Exclude concurrent launches through publication."""

    def __init__(self, sid, n):
        if ct.sizeof(Packed) != 10832 or not 0 < n <= LIMIT:
            raise ValueError("invalid UVM ABI or page count")
        self.sid, self.n, self.gen, self.mask = sid, n, 0, 0
        self.send(PREPARE)

    def send(self, op, mask=0, *, profile=False, test_abort=False):
        if mask < 0 or mask >> self.n:
            raise ValueError("invalid pages")
        p = Packed()
        r = p.req
        r.version = 1
        r.size = ct.sizeof(Request)
        r.session = self.sid
        r.generation = self.gen
        r.operation = op
        if op == MOVE and (not mask or mask & self.mask not in (0, mask)):
            raise ValueError("MOVE requires a non-empty, single-owner delta")
        r.flags = 1 | (4 if profile else 0) | (2 if test_abort else 0)
        r.old = int(bool(mask & self.mask))
        r.new = 1 - r.old
        ct.memmove(p.mask, mask.to_bytes(LIMIT // 8, "little"), LIMIT // 8)
        with sa._static_alias_lock:
            sess = sa._static_alias_sessions[0]
            if sess.session_id != self.sid or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("requires quiesced original session")
            start = perf_counter_ns()
            torch.cuda.synchronize(0)
            rc = sa._libc_ioctl(sess.fd, 106, p)
            ns = perf_counter_ns() - start
        if (
            not rc
            and p.status
            and r.rolled_back
            and not r.poisoned
            and r.generation == self.gen
            and r.count == self.n
            and int.from_bytes(bytes(p.mask), "little") == self.mask
        ):
            raise RolledBack("ownership unchanged")
        changed = op == MOVE
        if (
            rc
            or r.poisoned
            or p.status
            or r.rolled_back
            or r.count != self.n
            or r.generation != self.gen + int(changed or op == PREPARE)
            or int.from_bytes(bytes(p.mask), "little")
            != (self.mask ^ mask if changed else self.mask)
            or (changed and r.changed != mask.bit_count())
        ):
            raise RuntimeError(
                f"pack failed {op=} {rc=} {p.status=} {r.poisoned=} "
                f"{r.generation=} {r.count=}"
            )
        self.gen = r.generation
        if changed:
            self.mask ^= mask
        return {
            "wall_ms": ns / 1e6,
            "driver_ms": r.wall_ns / 1e6,
            "batches": r.batches,
            "gen": self.gen,
            **({"profile": unpack_profile(r)} if profile else {}),
        }


def require(result):
    if not result["ok"]:
        raise RuntimeError(str(result)[:1200])
    return result


@contextmanager
def arena(pages):
    unit = 2 << 20
    size = pages * PAGE
    if size % unit or not 0 < pages <= LIMIT or torch.cuda.current_device() != 0:
        raise ValueError("expected aligned single-GPU arena on device 0")
    torch.cuda.init()
    uvm.ensure_uvm_runtime_library()
    rt = ct.CDLL("libcudart.so.12")
    ptr = ct.c_void_p()
    length = 2 * size + unit
    if rt.cudaMallocManaged(ct.byref(ptr), ct.c_size_t(length), 1):
        raise MemoryError("managed arena")
    sid = 0
    try:
        st = torch._C._construct_storage_from_data_pointer(
            ptr.value, torch.device("cuda:0"), length
        )
        pad = (-ptr.value) % unit
        raw = torch.empty(0, device="cuda", dtype=torch.uint8).set_(
            st, pad, (2 * size,), (1,)
        )
        kv, exp = raw.chunk(2)
        a, b = kv.data_ptr(), exp.data_ptr()
        ct.memset(a, 0, 2 * size)
        result = uvm.batch_prepare_ranges_for_native_remote_access_with_executor(
            [(a, size), (b, size)], sync=True, device=0
        )
        if result[0] != 2:
            raise RuntimeError(str(result)[:1000])
        slots = [
            (a + i * unit, unit, 7200, i, i, 0, uvm.UVM_MOE_SLOT_REMAP_FLAG_NO_EVICT)
            for i in range(size // unit)
        ]
        require(uvm.driver_slot_preallocate_ranges(slots))
        flag = sa.UVM_MOE_STATIC_ALIAS_ENTRY_FLAG_PTE_64K
        entries = [
            (7200, i, i, flag | rw, base + i * unit, unit, 0)
            for i in range(len(slots))
            for base, rw in [(a, 1), (b, 0)]
        ]
        for start in range(0, len(entries), 4000):
            mapped = sa.driver_static_alias_map(
                entries[start : start + 4000], session_id=sid
            )
            sid = mapped.get("session_id") or sid
            require(mapped)
        require(
            sa.driver_static_alias_seal(
                sid, expected_alias_count=len(entries), expected_alias_bytes=2 * size
            )
        )
        yield Pack(sid, pages), kv, exp
    finally:
        if sid:
            result = require(
                sa.driver_static_alias_destroy(
                    sid, release_backing=True, synchronize=True
                )
            )
            assert result["released_backing_bytes"] == size
        uvm.close_uvm_slot_direct_session()
        torch.cuda.synchronize()
        if rt.cudaFree(ptr):
            raise RuntimeError("arena cleanup")
