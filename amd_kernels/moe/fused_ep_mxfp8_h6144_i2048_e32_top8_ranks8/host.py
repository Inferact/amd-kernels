# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel host: the per-rank pool and control words mapped on every peer, the token-count dispatch and the
launch of the fused kernel (``kernel.compile_fused``)."""
import ctypes
import functools
from dataclasses import dataclass

import torch
import torch.distributed as dist

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import CTL_BYTES, E, H, I, NE_MAX, READY_STRIDE, TM, TOPK, compile_fused, pool_layout, scratch_sizes

MAX_TOKENS = TM
ND = 128  # dispatch workgroups per rank
BLOCKS = 256  # persistent workgroups, one a CU, their first items queued per XCD (8): fewer CUs never finish
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weights for an expert with several blocks, waves per
# workgroup, persistent workgroups). FP8 weight operands are 8 dwords per lane, so the 4-wave bodies take 300-352
# VGPRs (one workgroup per CU): every tier launches at most 256 workgroups, and bm 64 serves every count above the
# 32-row tier (128-row FP8 bodies spill).
DISPATCH = (
    (2, (16, 4, 4, 2, 0, 256, 3, 0, False, 4, 256)),
    (8, (16, 4, 4, 2, 0, 256, 3, 0, False, 4, 256)),
    (48, (16, 4, 4, 2, 0, 256, 3, 0, False, 4, 256)),
    (160, (32, 1, 3, 2, 3, 256, 3, 3, True, 4, 256)),
    (MAX_TOKENS, (64, 1, 2, 2, 4, 256, 2, 6, True, 8, 256)),
)


def sized_tokens(m: int, rows_hint=None) -> int:
    """The token count the tiles are sized for: twice ``m`` up to 160 (the rank that owns hot experts receives more
    rows than its tokens' share), at least ``rows_hint``; from 9 tokens the 32-row tier, from 49 the 8-wave 64-row tier.
    Ranks of one layer can pass ``rows_hint`` = the largest token count over the ranks (identical on all of them), so
    that a rank with few or no tokens sizes its tiles for the rows it receives, not for its own."""
    s = max(m, min(2 * m, DISPATCH[-2][0]), min(rows_hint or 0, MAX_TOKENS), 1)
    if m > 8:
        s = max(s, DISPATCH[3][0])
    if m > 48:
        s = max(s, DISPATCH[3][0] + 1)
    return s


def config_for(n_tokens: int):
    return next(cfg for bound, cfg in DISPATCH if n_tokens <= bound)


# tokens per rank (and rows hint) up to which a call runs the shared expert: every tier (blocks of at most
# ``kernel.SHARED_MAX_BM`` rows)
SHARED_TOKENS = MAX_TOKENS


def _shared_fits(m: int, rows_hint=None) -> bool:
    return max(m, min(rows_hint or 0, MAX_TOKENS)) <= SHARED_TOKENS


def fp8_shared_layout(w13, w13_scale, w2, w2_scale) -> tuple[torch.Tensor, ...]:
    """A layer's MXFP8 shared expert (``w13 [4096, 6144]`` gate rows then up rows, ``w13_scale [4096, 192]``, ``w2
    [6144, 2048]``, ``w2_scale [6144, 64]``; e4m3 / e8m0 per 1x32) -> the flat u8 kernel bytes ``(w13, w13_scale, w2,
    w2_scale)`` that follow the local experts' ``ExpertWeights`` tensors (one expert slot each, the routed layouts)."""
    from .reference import w13_layout, w13_scale_layout, w2_layout, w2_scale_layout

    u8 = torch.uint8
    parts = (w13_layout(w13.view(u8).reshape(1, 2 * I, H)),
             w13_scale_layout(w13_scale.view(u8).reshape(1, 2 * I, H // 32)),
             w2_layout(w2.view(u8).reshape(1, H, I)), w2_scale_layout(w2_scale.view(u8).reshape(1, H, I // 32)))
    return tuple(t.contiguous().view(-1) for t in parts)


@dataclass
class ExpertWeights:
    """One layer's local experts (32, or ``epr`` <= 63 with redundant experts, <= 62 with the shared expert) in the
    kernel layouts (a pure permutation of the checkpoint bytes); ``shared_expert``: followed by the layer's MXFP8
    shared expert (``fp8_shared_layout``)."""

    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    shared_expert: bool = False

    @classmethod
    def from_row_major(cls, w13, w13_scale, w2, w2_scale, shared_expert=None) -> "ExpertWeights":
        """From the checkpoint layouts of ``reference`` (uint8 views of the e4m3 and e8m0 tensors: ``w13 [E, 4096,
        6144]`` gate rows then up rows, ``w13_scale [E, 4096, 192]``, ``w2 [E, 6144, 2048]``, ``w2_scale [E, 6144,
        64]``); once, before graph capture. ``shared_expert``: the layer's MXFP8 shared expert ``(w13, w13_scale, w2,
        w2_scale)`` as ``fp8_shared_layout`` takes it, which calls of an ``ExpertParallel(shared_expert=True)`` add to
        every token where ``ExpertParallel.runs_shared_expert`` holds (new tensors: the load holds a transient copy of
        the local experts, ``with_shared_expert``)."""
        from .reference import w13_layout, w13_scale_layout, w2_layout, w2_scale_layout

        n = w13.shape[0]
        assert n <= NE_MAX and tuple(w13.shape[1:]) == (2 * I, H) and tuple(w2.shape[1:]) == (H, I)
        assert tuple(w13_scale.shape[1:]) == (2 * I, H // 32) and tuple(w2_scale.shape[1:]) == (H, I // 32)
        u8 = torch.uint8
        w = cls(
            w13_layout(w13.view(u8).contiguous()),
            w13_scale_layout(w13_scale.view(u8).contiguous()),
            w2_layout(w2.view(u8).contiguous()),
            w2_scale_layout(w2_scale.view(u8).contiguous()),
        )
        return w if shared_expert is None else w.with_shared_expert(*shared_expert)

    def with_shared_expert(self, w13, w13_scale, w2, w2_scale) -> "ExpertWeights":
        """These local experts followed by the FP8 shared expert (``fp8_shared_layout``'s inputs) in new tensors (a copy
        of the local experts; ``self`` can be freed after). A load holds one layer's local experts twice while it builds
        them (about 0.94 GiB per GPU at 49 local experts), if the caller frees each layer's old tensors before the next
        (as the vLLM path does)."""
        assert not self.shared_expert and self.w13.numel() <= (NE_MAX - 1) * 2 * I * H
        parts = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        extra = fp8_shared_layout(w13, w13_scale, w2, w2_scale)
        return ExpertWeights(*(torch.cat([t.view(-1), x]) for t, x in zip(parts, extra)), True)

    def routed(self) -> "ExpertWeights":
        """Views of the local experts alone (a call that does not run the shared expert)."""
        if not self.shared_expert:
            return self
        n = self.w13_scale.numel() // (2 * I * (H // 32)) - 1
        sizes = (2 * I * H, 2 * I * (H // 32), H * I, H * (I // 32))
        parts = (self.w13, self.w13_scale, self.w2, self.w2_scale)
        return ExpertWeights(*(t.view(-1)[: n * b] for t, b in zip(parts, sizes)))


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    lib = ops.load_hip_runtime()
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    return lib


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
    the global experts ``epr r`` .. ``epr r + epr - 1`` (``epr`` 32 by default). ``shared_expert``: calls may also run
    the layer's shared expert (weights with ``ExpertWeights.shared_expert``, at most ``NE_MAX - 1`` local experts);
    the pool then holds one more inbox row per token in every call and takes MXFP8 rows only."""

    def __init__(self, rank: int, world: int, group, device: torch.device, epr: int = E,
                 shared_expert: bool = False):
        assert world in (2, 4, 8) and 1 <= epr <= NE_MAX - int(shared_expert)
        self.rank, self.world, self.device, self.epr, self.group = rank, world, device, epr, group
        self.shared_expert = shared_expert
        self.nslot = TOPK + int(shared_expert)
        self.layout = pool_layout(world, epr, self.nslot)
        ptr, handle = _alloc_pool(self.layout["total"], device)
        ctl_ptr, ctl_handle = ops.allocate_shared_buffer_and_handle(CTL_BYTES)
        with torch.cuda.device(device):
            rc = _hip().hipMemset(ctypes.c_void_p(ctl_ptr), 0, CTL_BYTES)
        assert rc == 0, f"hipMemset(ctl) failed: {rc}"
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
        """The routed experts of this rank's ``m`` tokens over the experts of every rank: bf16 ``[m, 6144]``.
        ``x``: bf16 ``[m, 6144]`` (quantized in the dispatch) or MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 192]``;
        ``topk_ids`` ``[m, 8]`` int32 physical expert ids, rank-major (an id outside [0, epr * world) is not routed),
        ``topk_weights`` FP32 (applied as given). Every rank calls it once per layer, idle ranks with ``m`` = 0
        included. ``rows_hint``: a token count the tiles are sized for at least (a rank receives about the mean count
        over the ranks, ``8 x`` its share of experts).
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
        assert w.w13.numel() == (self.epr + int(sh)) * 2 * I * H, (w.w13.shape, self.epr)
        assert not sh or self.shared_expert, "a shared expert needs ExpertParallel(shared_expert=True)"
        assert not sh or _shared_fits(m, rows_hint), "the shared expert runs up to SHARED_TOKENS tokens"
        kwargs = {"nslot": self.nslot} if self.shared_expert else {}
        if sh:
            kwargs["shared_expert"] = True
        fn = compile_fused(world=self.world, epr=self.epr, nd=ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1,
                           tn2=tn2, pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=quant_in, **kwargs)
        _run_compiled(fn, x.view(-1) if quant_in else x.view(torch.uint8).view(-1), xs, tid, tw, w.w13.view(-1),
                      w.w13_scale.view(-1), self.q, self.s, w.w2.view(-1), w.w2_scale.view(-1), out, self.loc,
                      self.ready, self.rank, m, self._rows, *self.pool_addrs, *self.ctl_addrs,
                      torch.cuda.current_stream())
        return out[:m]
