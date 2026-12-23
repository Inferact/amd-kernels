# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel host: the per-rank pool and control words mapped on every peer, the token-count dispatch and the
launch of the fused kernel (``kernel.compile_fused``)."""
import ctypes
import functools
import struct
from dataclasses import dataclass

import torch
import torch.distributed as dist

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import (CTL_BYTES, E, H, I, LOC_PS, LOC_PS_HEAD, LOC_WORDS, NE_MAX, PS_LMAX, PS_ROWS, READY_STRIDE, TM,
                     TOPK, TRACE_WORDS, XCDS, compile_fused, max_blocks, pool_layout)

MAX_TOKENS = TM
ND = 128  # dispatch workgroups per rank
# on 8 ranks a rank with this many tokens or more has them sent by SENDERS workgroups, not ND (8-wave tier)
SEND_FROM = 384
# from this many tokens on 8 ranks the shared expert's up projection is faster in the call than in launches of its own
UP_FROM = 256
# from this many tokens a rank forms its square sums in the combine (8-wave tier; benchmark_experts.py)
SQ_FROM = 192
# upper token bound -> (bm, GEMM1 K-waves, GEMM1 prefetch, GEMM1 16-column pairs per wave, GEMM1 ring stages,
# GEMM2 columns, GEMM2 prefetch, GEMM2 ring stages, cached weights for an expert with several blocks, waves per
# workgroup, persistent workgroups); fastest per DP8 decode count on 8 x MI350X (sweep_dispatch.py)
DISPATCH = (
    (2, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256)),
    (8, (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256)),
    (48, (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512)),
    (160, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256)),
    (192, (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 512)),
    (MAX_TOKENS, (64, 1, 2, 4, 4, 256, 3, 6, True, 8, 256)),
)
# Cross-rank wire-protocol invariant: each producer rank's GEMM2 writes H // tn2 square-sum partials per token into
# the owner's inbox, and the owner's _reduce_tile reads H // tn2 partials using its own tier's tn2. Ranks with unequal
# token counts may pick different DISPATCH tiers, so every tier must share one tn2.
assert len({cfg[5] for _, cfg in DISPATCH}) == 1
# w2 in the row layout (``ExpertWeights.w2_rows``): the same tiers; the weights share the GEMM2 activation ring's stages
# (an own 4-stage ring on the bm-16 tiers), so its stage count also sizes the weight ring's LDS.
# Last tier 4 stages, not 6: 0.8 % faster at T 1024 and 48 KiB less LDS (benchmark_experts.py --w2-rows on).
DISPATCH_W2R = DISPATCH[:-1] + ((MAX_TOKENS, DISPATCH[-1][1][:7] + (4,) + DISPATCH[-1][1][8:]),)
# the local state: every tier's TRACE words (from word 4096, TRACE_WORDS per workgroup) end before the push words
assert all(4096 + cfg[10] * TRACE_WORDS <= LOC_PS_HEAD for _, cfg in DISPATCH + DISPATCH_W2R)
assert LOC_PS + XCDS * PS_LMAX <= LOC_WORDS


def sized_tokens(m: int, rows_hint=None) -> int:
    """The token count the tiles are sized for: twice ``m`` up to 448 (the rank that owns hot experts receives more
    rows than its tokens' share), at least ``rows_hint``. Measured on 8 ranks (uniform / zipf / one rank's experts only):
    from 9 tokens the 32-row tier (bm 32, 160) is no slower than the 16-row one when routing is uniform and 25 % faster
    when it is not (T 16 hot 155 us against 206); from 49 tokens the 8-wave 64-row tier costs 3 % uniform and saves 6 %
    (zipf) and 25 % (hot)."""
    s = max(m, min(2 * m, 448), min(rows_hint or 0, MAX_TOKENS), 1)
    if m > 8:
        s = max(s, DISPATCH[3][0])
    if m > 48:
        s = max(s, DISPATCH[4][0] + 1)
    return s


def config_for(n_tokens: int, w2_rows: bool = False):
    return next(cfg for bound, cfg in (DISPATCH_W2R if w2_rows else DISPATCH) if n_tokens <= bound)


def _eps_bits(eps: float) -> int:
    return struct.unpack("<i", struct.pack("<f", eps))[0]


@dataclass
class ExpertWeights:
    """One layer's local experts (32, or ``epr`` <= 63 with redundant experts) in the kernel layouts (a pure
    permutation of the checkpoint bytes)."""

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    w2_rows: bool = False  # w2 codes in ``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``'s row layout; scales shuffled

    @classmethod
    def from_row_major(cls, w1, w1_scale, w2, w2_scale) -> "ExpertWeights":
        """From the checkpoint layouts of ``reference`` (uint8 views of the packed FP4 and e8m0 tensors); once, before
        graph capture. Same bytes as AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` with
        ``gate_up=False``."""
        from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

        n = w1.shape[0]
        assert n <= NE_MAX and w1.shape[1:] == (I, H // 2) and w2.shape[1:] == (H, I // 2)
        u8 = torch.uint8
        return cls(
            shuffle_weight_a16w4(w1.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w1_scale.view(u8).reshape(-1, H // 32), n, False).view(u8).contiguous(),
            shuffle_weight_a16w4(w2.view(u8), 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(w2_scale.view(u8).reshape(-1, I // 32), n, False).view(u8).contiguous(),
        )

    @classmethod
    def from_shuffled(cls, w1, w1_scale, w2, w2_scale, w2_rows=False) -> "ExpertWeights":
        """Tensors already in those layouts (vLLM's AITER MXFP4 MoE weights): uint8 views, no copy. ``w2_rows``: w2's
        codes already re-laid to the row layout (``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``'s
        ``w2_shuffled_to_rows_``)."""
        u8 = torch.uint8
        return cls(w1.view(u8), w1_scale.view(u8), w2.view(u8), w2_scale.view(u8), w2_rows)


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
    the global experts ``epr * r`` .. ``epr * r + epr - 1``."""

    def __init__(self, rank: int, world: int, group, device: torch.device, epr: int = E, max_tokens: int = MAX_TOKENS,
                 push: bool = True):
        """``max_tokens``: the most tokens a rank passes in one call. ``push`` False: no call pushes its rows from
        movers (e.g. every call returns MXFP8). The pool holds the movers' staging rows (256 MiB) only on 8 ranks with
        ``push`` and enough tokens for a rank to receive ``PS_ROWS`` rows; otherwise every call stores its rows to the
        owners from the tiles."""
        assert world in (2, 4, 8) and 1 <= epr <= NE_MAX and 0 <= max_tokens <= MAX_TOKENS
        self.rank, self.world, self.device, self.epr, self.group = rank, world, device, epr, group
        self.staged = push and world == 8 and world * max_tokens * TOPK >= PS_ROWS
        self.layout = pool_layout(world, epr, self.staged)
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
        self.loc = torch.zeros(LOC_WORDS, dtype=torch.int32, device=device)
        self.ready = torch.zeros((max_blocks(world, 16, epr) + 1) * READY_STRIDE // 4, dtype=torch.int32, device=device)
        rows = max_blocks(world, 128, epr) * 128
        self.q = torch.empty(rows * I, dtype=torch.uint8, device=device)
        self.s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=device)
        self._rows = rows
        self._up_x = None  # the shared up projection's MXFP8 input rows (``shared_up_weights``)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def serves_shared_up(self, m: int) -> bool:
        """Whether a call on ``m`` bf16 rows is faster with ``shared_up`` than with launches of its own for the shared
        expert's up projection."""
        return self.world == 8 and UP_FROM <= m <= MAX_TOKENS

    def shared_up_weights(self, codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A shared expert's up weight as ``shared_up`` takes it: its fp8 codes ``[8192, 8192]`` in AITER's
        ``shuffle_weight`` layout (no copy) and a copy of its row-major e8m0 scales ``[8192, 256]`` (2 MiB) with the
        bytes of 4 consecutive 128-K steps in one word. Once a layer, before ``warm_up``."""
        assert codes.shape == (H, H) and scales.shape == (H, H // 32) and codes.is_contiguous()
        if self._up_x is None:
            self._up_x = torch.empty(TM * (H + H // 32), dtype=torch.uint8, device=self.device)
        return codes.view(torch.uint8), scales.view(torch.uint8).view(H, H // 512, 4, 4).transpose(2, 3).contiguous()

    def warm_up(self, w: ExpertWeights, fp8_return: bool = False, shared_up=None) -> None:
        """A collective before graph capture: runs every variant (token-count tier x MXFP8 / bf16 rows) once on batches
        nobody routes, so nothing compiles while serving; ``fp8_return`` as the calls will use it, and ``w``'s w2
        layout (``w2_rows``) as theirs; with ``shared_up`` also the variant that takes it."""
        dev = self.device
        seen = {}
        for bound, cfg in DISPATCH_W2R if getattr(w, "w2_rows", False) else DISPATCH:
            seen.setdefault(cfg, bound)
        scale = torch.zeros((self.epr * self.world, H), dtype=torch.float32, device=dev)
        ids = torch.full((1, TOPK), -1, dtype=torch.int32, device=dev)
        tw = torch.zeros((1, TOPK), dtype=torch.float32, device=dev)
        x_bf16 = torch.zeros((1, H), dtype=torch.bfloat16, device=dev)
        x_fp8 = torch.zeros((1, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.zeros((1, H // 32), dtype=torch.uint8, device=dev)
        for bound in seen.values():
            self(x_bf16, None, w, tw, ids, scale, 1e-6, rows_hint=bound, fp8_return=fp8_return)
            self(x_fp8, xs, w, tw, ids, scale, 1e-6, rows_hint=bound, fp8_return=fp8_return)
        if shared_up is not None:
            self(x_bf16, None, w, tw, ids, scale, 1e-6, rows_hint=MAX_TOKENS, fp8_return=fp8_return, shared_up=shared_up)
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)

    def __call__(self, x, x_scales, w: ExpertWeights, topk_weights, topk_ids, norm_scale, eps, out=None,
                 rows_hint=None, fp8_return=False, shared_up=None):
        """The routed experts of this rank's ``m`` tokens over the experts of every rank, each normalized with its
        expert's scale and route-weighted: bf16 ``[m, 8192]``. ``x``: bf16 ``[m, 8192]`` (quantized in the dispatch) or
        MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 256]``; ``topk_ids`` ``[m, 8]`` int32 physical expert ids,
        rank-major (an id outside [0, epr * world) is not routed), ``topk_weights`` FP32; ``norm_scale`` FP32
        ``[epr * world, 8192]``: every physical expert's output norm scale. Every rank calls it once per layer, idle
        ranks with ``m`` = 0 included. ``rows_hint``: a token count the tiles are sized for at least.
        ``fp8_return``: the expert outputs travel back as MXFP8 rather than bf16 (half the return bytes;
        ``reference.ep_reference`` with ``fp8_return``); every rank of a call passes the same value. ``w.w2_rows``:
        w2's codes in the row layout (the same output bits as the shuffled layout).
        ``shared_up`` (``shared_up_weights``; 8 ranks, bf16 rows, tiles sized for more than 48 tokens; each rank decides
        for itself): the workgroups that wait for the ranks' rows compute the shared expert's ``relu(x W^T)^2`` of the
        ``m`` rows, and the call returns ``(routed, (codes [m, 8192], scales [m, 256]))``, MXFP8."""
        m = x.shape[0]
        assert 0 <= m <= MAX_TOKENS and x.shape[1] == H
        dev = x.device
        w2r = bool(getattr(w, "w2_rows", False))  # this class or the experts package's ``ExpertWeights``
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = config_for(sized_tokens(m, rows_hint), w2r)
        quant_in = x.dtype == torch.bfloat16
        if out is None:
            out = torch.empty((max(m, 1), H), dtype=torch.bfloat16, device=dev)
        tid = topk_ids.contiguous().int().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        xs = x_scales.view(torch.uint8).view(-1) if x_scales is not None else tid
        assert w.w1.numel() == self.epr * I * (H // 2), (w.w1.shape, self.epr)
        assert norm_scale.shape == (self.epr * self.world, H) and norm_scale.dtype == torch.float32
        up_args, up = [0] * 4, None
        if shared_up is not None:
            assert self.world == 8 and quant_in and nwv == 8 and self._up_x is not None
            up = torch.empty(TM * (H + H // 32), dtype=torch.uint8, device=dev)
            up_args = [t.data_ptr() for t in (self._up_x, *shared_up, up)]
        fn = compile_fused(world=self.world, epr=self.epr, nd=ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1,
                           tn2=tn2, pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=quant_in, fp8_ret=fp8_return,
                           w2r=int(w2r), sq_from=SQ_FROM, push=self.staged,
                           send_from=SEND_FROM if self.world == 8 else 0, shared_up=up is not None)
        _run_compiled(fn, x.view(-1) if quant_in else x.view(torch.uint8).view(-1), xs, tid, tw, w.w1.view(-1),
                      w.w1_scale.view(-1), self.q, self.s, w.w2.view(-1), w.w2_scale.view(-1), out,
                      norm_scale.contiguous().view(-1), self.loc, self.ready, self.rank, m, self._rows,
                      _eps_bits(eps), *self.pool_addrs, *self.ctl_addrs, *up_args, torch.cuda.current_stream())
        if up is None:
            return out[:m]
        codes, scales = up[: m * H].view(m, H), up[TM * H :][: m * (H // 32)].view(m, H // 32)
        return out[:m], (codes.view(torch.float8_e4m3fn), scales)
