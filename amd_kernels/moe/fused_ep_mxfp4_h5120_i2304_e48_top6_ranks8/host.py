# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel host: the per-rank pool and control words mapped on every peer, the token-count dispatch and the
launch of the fused kernel (``kernel.compile_fused``)."""
import array
import ctypes
import functools
import os
import socket
import uuid
from dataclasses import dataclass

import torch
import torch.distributed as dist

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import (
    CTL_BYTES,
    E,
    H,
    I,
    LIN_STRIDE,
    NE_MAX,
    READY_STRIDE,
    TM,
    TOPK,
    compile_fused,
    pool_layout,
    scratch_sizes,
)

MAX_TOKENS = TM
ND = 128  # dispatch workgroups per rank
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weights for an expert with several blocks, waves per
# workgroup, persistent workgroups); tiles as moe/mxfp4_h5120_i2304_e48_top6 (its benchmark sweeps)
DISPATCH = (
    (2, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256)),
    (8, (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256)),
    (48, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512)),
    (160, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256)),
    # bm 64 to 512 rows: ep8x49 bm64 vs bm128 crossover at 480-544 rows uniform, ~640 zipf (448..1024 swept)
    (512, (64, 1, 2, 2, 4, 256, 3, 6, True, 8, 256)),
    (MAX_TOKENS, (128, 1, 2, 2, 3, 256, 3, 3, True, 8, 256)),
)


def sized_tokens(m: int, rows_hint=None) -> int:
    """The token count the tiles are sized for: twice ``m`` up to 512 (the rank that owns hot experts receives more
    rows than its tokens' share), at least ``rows_hint``. Measured on 8 ranks (uniform / zipf / one rank's experts only):
    from 9 tokens the 32-row tier (bm 32, 160) is no slower than the 16-row one when routing is uniform and 25 % faster
    when it is not (T 16 hot 155 us against 206); from 49 tokens the 8-wave 64-row tier costs 3 % uniform and saves 6 %
    (zipf) and 25 % (hot)."""
    s = max(m, min(2 * m, DISPATCH[-2][0]), min(rows_hint or 0, MAX_TOKENS), 1)
    if m > 8:
        s = max(s, DISPATCH[3][0])
    if m > 48:
        s = max(s, DISPATCH[3][0] + 1)
    return s


def config_for(n_tokens: int):
    return next(cfg for bound, cfg in DISPATCH if n_tokens <= bound)


# tokens per rank (and rows hint) up to which a call runs the shared expert: every tier (the 128-row tier runs it in
# 64-row blocks, ``kernel.SHARED_MAX_BM``; 8 ranks, epr 49, uniform: +9 us in the launch at 768 tokens against 65 us
# for the stock MXFP8 chain beside it)
SHARED_TOKENS = MAX_TOKENS


def _shared_fits(m: int, rows_hint=None) -> bool:
    return max(m, min(rows_hint or 0, MAX_TOKENS)) <= SHARED_TOKENS


def _fp8_w13_layout(w13: torch.Tensor) -> torch.Tensor:
    """FP8 ``[2I, H]`` u8 (gate rows, then up rows) -> ``[I/16, 2 (gate, up), H/128, half 2, klane 4, nlane 16, 16 B]``
    (the FP8 operand of the scaled MFMA: lane group q holds K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q))."""
    v = w13.view(2, I // 16, 16, H // 128, 2, 4, 16)
    return v.permute(1, 0, 3, 4, 5, 2, 6).contiguous()


def _fp8_w2_layout(w2: torch.Tensor) -> torch.Tensor:
    """FP8 ``[H, I]`` u8 -> ``[H/16, I/128, half 2, klane 4, nlane 16, 16 B]``."""
    return w2.view(H // 16, 16, I // 128, 2, 4, 16).permute(0, 2, 3, 4, 1, 5).contiguous()


def _row_scales(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """e8m0 ``[n, k/32]``: per row as given, or 32 x 32 blocks ``[n/32, k/32]`` repeated over their rows (exact)."""
    s = scale.view(torch.uint8)
    if s.shape == (n // 32, k // 32):
        s = s.repeat_interleave(32, dim=0)
    assert s.shape == (n, k // 32), s.shape
    return s.contiguous()


def fp8_shared_layout(w13, w13_scale, w2, w2_scale) -> tuple[torch.Tensor, ...]:
    """A layer's FP8 shared expert -> the flat u8 kernel bytes ``(w13, w13_scale, w2, w2_scale)`` that follow the local
    experts' ``ExpertWeights`` tensors (two expert slots of weights each, one of scales; a pure permutation of the
    codes, the block scales repeated per row). Inputs: e4m3 ``w13 [4608, 5120]`` (gate rows, then up rows), ``w2
    [5120, 2304]``; e8m0 scales per 32 x 32 block (``[144, 160]``, ``[160, 72]``) or per row and 32 K (``[4608,
    160]``, ``[5120, 72]``)."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    u8 = torch.uint8
    f13, f2 = w13.view(u8), w2.view(u8)
    assert f13.shape == (2 * I, H) and f2.shape == (H, I)
    s13 = shuffle_scale_a16w4(_row_scales(w13_scale, 2 * I, H), 1, True)
    s2 = shuffle_scale_a16w4(_row_scales(w2_scale, H, I), 1, False)
    return tuple(t.view(u8).contiguous().view(-1) for t in (_fp8_w13_layout(f13), s13, _fp8_w2_layout(f2), s2))


@dataclass
class ExpertWeights:
    """One layer's local experts (48, or ``epr`` <= 63 with redundant experts, <= 62 with the shared expert) in the
    kernel layouts (a pure permutation of the checkpoint bytes); ``shared_expert``: followed by the layer's FP8 shared
    expert (``fp8_shared_layout``)."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    shared_expert: bool = False

    @classmethod
    def from_row_major(cls, w13, w13_scale, w2, w2_scale, shared_expert=None) -> "ExpertWeights":
        """From the checkpoint layouts of ``reference`` (uint8 views of the packed FP4 and e8m0 tensors); once, before
        graph capture. Same bytes as AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4``. ``shared_expert``:
        the layer's FP8 shared expert ``(w13, w13_scale, w2, w2_scale)`` as ``fp8_shared_layout`` takes it, which calls
        of an ``ExpertParallel(shared_expert=True)`` add to every token where ``ExpertParallel.runs_shared_expert``
        holds (new tensors: the load holds a transient copy of the local experts, ``with_shared_expert``)."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        n = w13.shape[0]
        assert n <= NE_MAX and w13.shape[1:] == (2 * I, H // 2) and w2.shape[1:] == (H, I // 2)
        u8 = torch.uint8
        w = cls(
            shuffle_weight_a16w4(w13.view(u8), 16, True).view(u8).contiguous(),
            shuffle_scale_a16w4(w13_scale.view(u8).reshape(-1, H // 32), n, True).view(u8).contiguous(),
            shuffle_weight_a16w4(w2.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, I // 32), n, False).view(u8).contiguous(),
        )
        return w if shared_expert is None else w.with_shared_expert(*shared_expert)

    def with_shared_expert(self, w13, w13_scale, w2, w2_scale) -> "ExpertWeights":
        """These local experts followed by the FP8 shared expert (``fp8_shared_layout``'s inputs) in new tensors (a copy
        of the local experts; ``self`` can be freed after). A load holds one layer's local experts twice while it builds
        them (about 0.94 GiB per GPU at 49 local experts), if the caller frees each layer's old tensors before the next
        (as the vLLM path does)."""
        assert not self.shared_expert and self.w13.numel() <= (NE_MAX - 1) * 2 * I * (H // 2)
        parts = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        extra = fp8_shared_layout(w13, w13_scale, w2, w2_scale)
        return ExpertWeights(*(torch.cat([t.view(-1), x]) for t, x in zip(parts, extra)), True)

    def routed(self) -> "ExpertWeights":
        """Views of the local experts alone (a call that does not run the shared expert)."""
        if not self.shared_expert:
            return self
        n = self.w13_scale.numel() // (2 * I * (H // 32)) - 1
        sizes = (2 * I * (H // 2), 2 * I * (H // 32), H * (I // 2), H * (I // 32))
        parts = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        return ExpertWeights(*(t.view(-1)[: n * b] for t, b in zip(parts, sizes)))


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class _HipMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _HipMemAllocProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _HipMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", ctypes.c_ubyte * 8),
    ]


class _HipMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _HipMemLocation), ("flags", ctypes.c_int)]


@functools.cache
def _hip():
    lib = ops.load_hip_runtime()
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    return lib


@functools.cache
def _hip_vmm():
    lib = _hip()
    lib.hipMemGetAllocationGranularity.argtypes = [
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_HipMemAllocProp), ctypes.c_int,
    ]
    lib.hipMemAddressReserve.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong,
    ]
    lib.hipMemAddressFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.hipMemCreate.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.POINTER(_HipMemAllocProp), ctypes.c_ulonglong,
    ]
    lib.hipMemRelease.argtypes = [ctypes.c_void_p]
    lib.hipMemExportToShareableHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong]
    lib.hipMemImportFromShareableHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_int]
    lib.hipMemMap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulonglong,
    ]
    lib.hipMemUnmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.hipMemSetAccess.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_HipMemAccessDesc), ctypes.c_size_t,
    ]
    return lib


def _try_alloc_linearized_pools(rank: int, world: int, group, device: torch.device, nbytes: int):
    """Map all ``world`` ranks' pools into one contiguous ``world * LIN_STRIDE`` VA window via HIP VMM + POSIX FD
    exchange. Returns ``(pools, handles)`` on success or ``None`` if any rank cannot use VMM (caller falls back to
    ``hipIpcOpenMemHandle``)."""
    if nbytes > LIN_STRIDE or world * LIN_STRIDE > (1 << 31):
        return None
    dev_id = device.index if device.index is not None else torch.cuda.current_device()
    base = ctypes.c_void_p()
    local_h = ctypes.c_void_p()
    imported: list[ctypes.c_void_p] = []
    mapped: list[int] = []
    fds_to_close: list[int] = []
    ok = True
    try:
        hip = _hip_vmm()
        prop = _HipMemAllocProp()
        prop.type = 1                  # hipMemAllocationTypePinned
        prop.requestedHandleTypes = 1  # hipMemHandleTypePosixFileDescriptor
        prop.location = _HipMemLocation(1, dev_id)  # hipMemLocationTypeDevice
        gran = ctypes.c_size_t(0)
        if hip.hipMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) != 0:
            ok = False
        elif gran.value == 0 or LIN_STRIDE % gran.value != 0:
            ok = False
        else:
            with torch.cuda.device(device):
                if hip.hipMemAddressReserve(ctypes.byref(base), world * LIN_STRIDE, gran.value, None, 0) != 0:
                    ok = False
                elif hip.hipMemCreate(ctypes.byref(local_h), LIN_STRIDE, ctypes.byref(prop), 0) != 0:
                    ok = False
                else:
                    local_fd = ctypes.c_int(-1)
                    if hip.hipMemExportToShareableHandle(ctypes.byref(local_fd), local_h, 1, 0) != 0:
                        ok = False
                    else:
                        fds_to_close.append(local_fd.value)
    except Exception:
        ok = False

    if not all(_exchange(ok, rank, world, group)):
        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass
        if local_h.value:
            _hip_vmm().hipMemRelease(local_h)
        if base.value:
            _hip_vmm().hipMemAddressFree(base, world * LIN_STRIDE)
        return None

    tag = _exchange(uuid.uuid4().hex if rank == 0 else "", rank, world, group)[0]
    sock_addr = f"\0amd_kernels_ep_vmm_{tag}_{rank}"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_addr)
    srv.listen(world)
    dist.barrier(group=group)

    peer_fds = {rank: fds_to_close[0]}
    for r in range(world):
        if r == rank:
            for _ in range(world - 1):
                conn, _ = srv.accept()
                try:
                    conn.sendmsg([b"x"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fds_to_close[0]]))])
                finally:
                    conn.close()
        else:
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cli.connect(f"\0amd_kernels_ep_vmm_{tag}_{r}")
            try:
                _, anc, _, _ = cli.recvmsg(1, socket.CMSG_SPACE(array.array("i").itemsize))
                fd_arr = array.array("i")
                for level, ctype, data in anc:
                    if level == socket.SOL_SOCKET and ctype == socket.SCM_RIGHTS:
                        fd_arr.frombytes(data[: fd_arr.itemsize])
                peer_fds[r] = fd_arr[0]
                fds_to_close.append(fd_arr[0])
            finally:
                cli.close()
    dist.barrier(group=group)
    srv.close()

    hip = _hip_vmm()
    handles: list[ctypes.c_void_p] = []
    map_ok = True
    try:
        with torch.cuda.device(device):
            for r in range(world):
                if r == rank:
                    h = local_h
                else:
                    h = ctypes.c_void_p()
                    if hip.hipMemImportFromShareableHandle(
                        ctypes.byref(h), ctypes.c_void_p(peer_fds[r]), 1
                    ) != 0:
                        map_ok = False
                        break
                    imported.append(h)
                addr = base.value + r * LIN_STRIDE
                if hip.hipMemMap(ctypes.c_void_p(addr), LIN_STRIDE, 0, h, 0) != 0:
                    map_ok = False
                    break
                mapped.append(addr)
                handles.append(h)
            if map_ok:
                desc = _HipMemAccessDesc(_HipMemLocation(1, dev_id), 3)  # hipMemAccessFlagsProtReadWrite
                if hip.hipMemSetAccess(base, world * LIN_STRIDE, ctypes.byref(desc), 1) != 0:
                    map_ok = False
    except Exception:
        map_ok = False
    finally:
        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass

    if not all(_exchange(map_ok, rank, world, group)):
        for addr in mapped:
            hip.hipMemUnmap(ctypes.c_void_p(addr), LIN_STRIDE)
        for h in imported:
            hip.hipMemRelease(h)
        if local_h.value:
            hip.hipMemRelease(local_h)
        if base.value:
            hip.hipMemAddressFree(base, world * LIN_STRIDE)
        return None

    pools = [base.value + r * LIN_STRIDE for r in range(world)]
    return pools, handles


def _alloc_pool(nbytes: int, device: torch.device) -> tuple[int, bytes]:
    """A hipMalloc pool (coarse-grained, never freed) -> (pointer, IPC handle bytes)."""
    hip = _hip()
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        rc = hip.hipMalloc(ctypes.byref(ptr), nbytes)
    assert rc == 0, f"hipMalloc({nbytes}) failed: {rc}"
    handle = _IpcHandle()
    rc = hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr)
    assert rc == 0, f"hipIpcGetMemHandle failed: {rc}"
    return ptr.value, ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle))


def _open_pool(handle: bytes, device: torch.device) -> int:
    hip = _hip()
    ptr = ctypes.c_void_p()
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), handle, len(handle))
    with torch.cuda.device(device):
        rc = hip.hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1)
    assert rc == 0, f"hipIpcOpenMemHandle failed: {rc}"
    return ptr.value


def _exchange(obj, rank: int, world: int, group) -> list:
    out = [[None] for _ in range(world)]
    out[rank][0] = obj
    ranks = sorted(dist.get_process_group_ranks(group=group))
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


class ExpertParallel:
    """One rank's pool, control words and scratch (a collective: every rank of the group creates it, before graph
    capture). One per process serves every layer; two calls must not run concurrently on one device. Rank ``r`` owns
    the global experts ``48 r`` .. ``48 r + 47``. ``shared_expert``: calls may also run the layer's shared expert
    (weights with ``ExpertWeights.shared_expert``, at most ``NE_MAX - 1`` local experts); the pool then holds one more
    inbox row per token in every call and takes MXFP8 rows only."""

    def __init__(self, rank: int, world: int, group, device: torch.device, epr: int = E,
                 shared_expert: bool = False):
        assert world in (2, 4, 8) and 1 <= epr <= NE_MAX - int(shared_expert)
        self.rank, self.world, self.device, self.epr, self.group = rank, world, device, epr, group
        self.shared_expert = shared_expert
        self.nslot = TOPK + int(shared_expert)
        self.layout = pool_layout(world, epr, self.nslot)
        ctl_ptr, ctl_handle = ops.allocate_shared_buffer_and_handle(CTL_BYTES)
        with torch.cuda.device(device):
            rc = _hip().hipMemset(ctypes.c_void_p(ctl_ptr), 0, CTL_BYTES)
        assert rc == 0, f"hipMemset(ctl) failed: {rc}"
        lin = _try_alloc_linearized_pools(rank, world, group, device, self.layout["total"])
        if lin is not None:
            pools, self._vmm_handles = lin
            self.linearized = True
            ctl_handles = _exchange(ctl_handle, rank, world, group)
            ctls = [ctl_ptr if r == rank else ops.open_mem_handle(h) for r, h in enumerate(ctl_handles)]
        else:
            self._vmm_handles = None
            self.linearized = False
            ptr, handle = _alloc_pool(self.layout["total"], device)
            peers = _exchange((handle, ctl_handle), rank, world, group)
            pools = [ptr if r == rank else _open_pool(h, device) for r, (h, _) in enumerate(peers)]
            ctls = [ctl_ptr if r == rank else ops.open_mem_handle(h) for r, (_, h) in enumerate(peers)]
        self.pool_addrs = pools + [0] * (8 - world)
        self.ctl_addrs = ctls + [0] * (8 - world)
        self.loc = torch.zeros(24576, dtype=torch.int32, device=device)
        rows, counters = scratch_sizes(world, epr, shared_expert)
        self.ready = torch.zeros(counters * READY_STRIDE // 4, dtype=torch.int32, device=device)
        self.q = torch.empty(rows * I, dtype=torch.uint8, device=device)
        self.s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=device)
        self._rows = rows
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def runs_shared_expert(self, w: ExpertWeights, m: int, rows_hint=None) -> bool:
        """Whether a call on ``m`` tokens runs ``w``'s shared expert: ``m`` and ``rows_hint`` up to ``SHARED_TOKENS``
        (every tier); else the caller runs the shared expert itself and calls with ``w.routed()``. The ranks may decide
        differently (every call keeps the pool's inbox rows)."""
        return w.shared_expert and _shared_fits(m, rows_hint)

    def warm_up(self, w: ExpertWeights) -> None:
        """A collective before graph capture: runs every variant (token-count tier x MXFP8 / bf16 rows; with a shared
        expert MXFP8 rows only, the routed experts alone in the tiers it skips) once on batches nobody routes, so
        nothing compiles while serving."""
        dev = self.device
        first = {}
        for m in range(1, MAX_TOKENS + 1):  # a tier the shared bound splits is warmed with and without it
            first.setdefault((config_for(sized_tokens(m)), self.shared_expert and self.runs_shared_expert(w, m)), m)
        for m in first.values():
            ids = torch.full((m, TOPK), -1, dtype=torch.int32, device=dev)
            tw = torch.zeros((m, TOPK), dtype=torch.float32, device=dev)
            if not self.shared_expert:
                self(torch.zeros((m, H), dtype=torch.bfloat16, device=dev), None, w, tw, ids)
            self(torch.zeros((m, H), dtype=torch.float8_e4m3fn, device=dev),
                 torch.zeros((m, H // 32), dtype=torch.uint8, device=dev),
                 w if self.runs_shared_expert(w, m) else w.routed(), tw, ids)
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)

    def __call__(self, x, x_scales, w: ExpertWeights, topk_weights, topk_ids, out=None, rows_hint=None):
        """The routed experts of this rank's ``m`` tokens over the experts of every rank: bf16 ``[m, 5120]``.
        ``x``: bf16 ``[m, 5120]`` (quantized in the dispatch) or MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 160]``;
        ``topk_ids`` ``[m, 6]`` int32 physical expert ids, rank-major (an id outside [0, epr * world) is not routed),
        ``topk_weights`` FP32. Every rank calls it once per layer, idle ranks with ``m`` = 0 included. ``rows_hint``: a
        token count the tiles are sized for at least (a rank receives about ``6 x`` the mean count over the ranks).
        ``w.shared_expert`` (``shared_expert=True``, MXFP8 ``x``, where ``runs_shared_expert`` holds): the output also
        holds the shared expert of every token."""
        m = x.shape[0]
        assert 0 <= m <= MAX_TOKENS and x.shape[1] == H
        quant_in = x.dtype == torch.bfloat16
        if quant_in and self.shared_expert:
            raise ValueError("a shared-expert pool takes MXFP8 rows only; use a pool without the shared expert for "
                             "bf16 input")
        dev = x.device
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = config_for(sized_tokens(m, rows_hint))
        if out is None:
            out = torch.empty((max(m, 1), H), dtype=torch.bfloat16, device=dev)
        tid = topk_ids.contiguous().int().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        xs = x_scales.view(torch.uint8).view(-1) if x_scales is not None else tid
        sh = w.shared_expert
        assert w.w13.numel() == (self.epr + 2 * int(sh)) * 2 * I * (H // 2), (w.w13.shape, self.epr)
        assert not sh or self.shared_expert, "a shared expert needs ExpertParallel(shared_expert=True)"
        assert not sh or _shared_fits(m, rows_hint), "the shared expert runs up to SHARED_TOKENS tokens"
        kwargs = {"nslot": self.nslot} if self.shared_expert else {}
        if sh:
            kwargs["shared_expert"] = True
        if self.linearized:
            kwargs["linearized"] = True
        fn = compile_fused(world=self.world, epr=self.epr, nd=ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1,
                           tn2=tn2, pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=quant_in, **kwargs)
        _run_compiled(fn, x.view(-1) if quant_in else x.view(torch.uint8).view(-1), xs, tid, tw, w.w13.view(-1),
                      w.w13_scale.view(-1), self.q, self.s, w.w2.view(-1), w.w2_scale.view(-1), out, self.loc,
                      self.ready, self.rank, m, self._rows, *self.pool_addrs, *self.ctl_addrs,
                      torch.cuda.current_stream())
        return out[:m]
