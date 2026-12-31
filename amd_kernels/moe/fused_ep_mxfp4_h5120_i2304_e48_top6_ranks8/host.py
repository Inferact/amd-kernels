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

from .kernel import (CTL_BYTES, E, H, I, NE_MAX, READY_STRIDE, SHARED_MAX_BM, TM, TOPK, compile_fused, pool_layout,
                     scratch_sizes)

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


# blocks of this many rows (the 128-row tier, from 513 sized tokens) return MXFP8 rows in a pool with fp8_return
FP8_RETURN_BM = 128
# and 64-row calls sized for this many tokens or more (8 ranks, epr 49, MXFP4 rows): sized 512 -5..-11 us, 240-480 +-1
FP8_RETURN_FROM = 511


def _mxfp8_return(bm: int, n_tokens: int) -> bool:
    """Whether a call of ``bm``-row blocks sized for ``n_tokens`` returns its routed rows as MXFP8 (a pool with
    ``fp8_return``; the combine reads MXFP8 only when every rank's call does)."""
    return bm >= FP8_RETURN_BM or (bm == 64 and n_tokens >= FP8_RETURN_FROM)

# with mixed_blocks, 64-row MXFP4 calls run mixed blocks from here (8 ranks, epr 49): -5..-12 us under the decode
# popularity at 336-512 tokens per rank, -60..-180 hot; +2..+11 uniform / Zipf 1.2 at 288-432 (hence an option)
MIX_FROM = 511

# tile-major XCD runs in the 128-row tier only: in the 64-row tier (sized 512) it lost up to 4 us under uniform routing
TILE_MAJOR_FROM = DISPATCH[-2][0] + 1


def _tile_major(n_tokens: int) -> bool:
    """Whether a call sized for ``n_tokens`` orders its multi-block experts' tiles column tile by column tile."""
    return n_tokens >= TILE_MAJOR_FROM


# with fp4_dispatch, a call whose rows hint is above this many tokens sends its routed rows as MXFP4: the 32- / 64-row
# tier boundary, so every rank runs the 64- or 128-row tier, whose GEMM1 bodies take MXFP4 rows
FP4_DISPATCH_HINT = DISPATCH[3][0]
# ExpertParallel(reg_epilogue=True): the register MXFP8 return epilogue, in the 64-row tier (8 ranks, epr 49, the
# 128-row tier: +9..+25 us hot, +1..+6 Zipf 1.2, with and without fp4_gemm2)
REG_EPILOGUE = True
# ExpertParallel(record_decode=True): the one-record item decode, in the 64-row tier (the 128-row tier's calls with
# the shared expert: +2..+6 us under every routing, +2.0..+2.6 under the decode popularity)
RECORD_DECODE = True
# fp4_gemm2: the 128-row tier's GEMM2 ring stages, in the LDS of 3 MXFP8 ones (8 ranks, epr 49: -1 us at 612-720 tokens)
A4G2_NB2_128 = 6


def _fp4_call(rows_hint) -> bool:
    """Whether an ``fp4_dispatch`` call with this rows hint sends MXFP4 rows: decided from the hint alone, so every rank
    must pass the same hint (vLLM: the DP group's largest token count); every rank's tier then reads MXFP4 rows
    (``sized_tokens`` >= the hint). A call whose ranks disagree traps on the device (``kernel.CTL_RF4``)."""
    return rows_hint is not None and min(rows_hint, MAX_TOKENS) > FP4_DISPATCH_HINT


def config_for(n_tokens: int):
    return next(cfg for bound, cfg in DISPATCH if n_tokens <= bound)


assert config_for(FP4_DISPATCH_HINT + 1)[0] >= 64, "MXFP4 rows need the 64- or 128-row tier's GEMM1 bodies"


def _mix_call(n_tokens: int, a4: bool) -> bool:
    """Whether a call sized for ``n_tokens`` (MXFP4 rows: ``a4``) runs the mixed 64- / 128-row blocks."""
    return a4 and MIX_FROM <= n_tokens and config_for(n_tokens)[0] == 64


# tokens per rank (and rows hint) up to which a call runs the shared expert: every tier (the 128-row tier runs it in
# 64-row blocks, ``kernel.SHARED_MAX_BM``; 8 ranks, epr 49, uniform: +9 us in the launch at 768 tokens against 65 us
# for the stock MXFP8 chain beside it)
SHARED_TOKENS = MAX_TOKENS


def _shared_fits(m: int, rows_hint=None) -> bool:
    return max(m, min(rows_hint or 0, MAX_TOKENS)) <= SHARED_TOKENS


# ExpertParallel(shared_split=True): the 128-row tier's shared GEMM2 tiles over the 8 XCD queues (8 ranks, epr 49:
# -6..-9 us at 612-720 tokens per rank under the decode popularity, -2..-9 uniform / Zipf 1.2, +3..+19 hot)
SHARED_SPLIT = True

EARLY_CLAIMS = True  # ExpertParallel(early_claims=True): the 64-row tier claims every record slot at once
MIXED_BLOCKS = True  # ExpertParallel(mixed_blocks=True): 64-row MXFP4 calls from MIX_FROM run mixed blocks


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
    the global experts ``48 r`` .. ``48 r + 47``. ``shared_expert``: calls may also run the layer's shared expert
    (weights with ``ExpertWeights.shared_expert``, at most ``NE_MAX - 1`` local experts); the pool then holds one more
    inbox row per token in every call and takes MXFP8 rows only. ``fp8_return`` (experimental, the same on every rank):
    calls in the 128-row tier, and 64-row calls from ``FP8_RETURN_FROM`` sized tokens, return the routed rows as MXFP8
    (``reference.ep_reference(mxfp8_return=True)``); the pool then holds an MXFP8 inbox too. ``fp4_dispatch``
    (experimental, the same on every rank): calls with a
    ``rows_hint`` above ``FP4_DISPATCH_HINT`` send the routed rows as MXFP4, quantized from the input
    (``reference.ep_reference(mxfp4_dispatch=True)``); the shared expert keeps the MXFP8 rows. Every rank must pass
    the same ``rows_hint`` to a call: ranks on both sides of the bound would read each other's rows in the wrong
    format, so such a call traps on the device. ``fp4_gemm2`` (experimental, with ``fp4_dispatch``): those calls also
    quantize the routed experts' activations (GEMM1's output) to MXFP4 and run GEMM2 as FP4 x FP4
    (``reference.ep_reference(mxfp4_gemm2=True)``); the shared expert keeps MXFP8. A rank-local choice (the
    activations never leave the rank). ``shared_split`` (with ``shared_expert``, rank-local): in the 128-row tier the
    shared expert's GEMM2 tiles go to the 8 XCD queues by column tile instead of XCD 0's run
    (``compile_fused(shared_split=True)``; the same outputs): faster under uniform and Zipf routing and the decode
    popularity, slower when one rank receives every route. ``reg_epilogue`` (with ``fp8_return``): the 64-row tier's
    calls with MXFP4 rows that return MXFP8 rows quantize them from the GEMM2 accumulators and store whole rows
    (``compile_fused(reg_epi=True)``; the same bytes).
    ``record_decode`` (the 64-row tier's calls with MXFP4 rows): the work loop decodes an item from one LDS record per
    expert (``compile_fused(dec_rec=True)``; the same items). Both rank-local, bitwise equal to the default.
    ``early_claims`` (rank-local): the 64-row tier's calls claim every record slot at once instead of once the route's
    rows are acknowledged (``compile_fused(early_claims=True)``; the same outputs): faster under uniform routing,
    slower under skewed routing. ``mixed_blocks`` (with ``fp4_dispatch``, the same on every rank): the 64-row tier's
    MXFP4-row calls from ``MIX_FROM`` sized tokens run the routed experts with more than 64 rows in 128-row blocks
    (``compile_fused(mix=True)``; the same outputs): faster under the model's decode expert popularity, slower under
    uniform routing."""

    def __init__(self, rank: int, world: int, group, device: torch.device, epr: int = E,
                 shared_expert: bool = False, fp8_return: bool = False, fp4_dispatch: bool = False,
                 shared_split: bool = False, fp4_gemm2: bool = False, reg_epilogue: bool = False,
                 record_decode: bool = False, early_claims: bool = False, mixed_blocks: bool = False):
        assert world in (2, 4, 8) and 1 <= epr <= NE_MAX - int(shared_expert)
        assert fp4_dispatch or not fp4_gemm2, "fp4_gemm2 runs in the calls with MXFP4 rows (fp4_dispatch)"
        self.rank, self.world, self.device, self.epr, self.group = rank, world, device, epr, group
        self.shared_expert = shared_expert
        self.fp8_return = fp8_return
        self.fp4_dispatch = fp4_dispatch
        self.fp4_gemm2 = fp4_gemm2
        self.shared_split = shared_split
        self.reg_epilogue = reg_epilogue
        self.record_decode = record_decode
        self.early_claims = early_claims
        self.mixed_blocks = mixed_blocks
        self.nslot = TOPK + int(shared_expert)
        self.layout = pool_layout(world, epr, self.nslot)
        ptr, handle = _alloc_pool(self.layout["total" if fp8_return else "slots8"], device)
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
        expert MXFP8 rows only, the routed experts alone in the tiers it skips; with ``fp4_dispatch`` also the calls
        with a hint above ``FP4_DISPATCH_HINT``) once on batches nobody routes, so nothing compiles while serving."""
        dev = self.device
        first = {}
        hints = (None, FP4_DISPATCH_HINT + 1) if self.fp4_dispatch else (None,)
        for hint in hints:
            for m in range(1, MAX_TOKENS + 1):  # a tier the shared bound splits is warmed with and without it
                a4 = self.fp4_dispatch and _fp4_call(hint)
                s = sized_tokens(m, hint)
                first.setdefault((config_for(s), self.shared_expert and self.runs_shared_expert(w, m, hint), a4,
                                  self.mixed_blocks and _mix_call(s, a4),
                                  self.fp8_return and _mxfp8_return(config_for(s)[0], s),
                                  _tile_major(s)), (m, hint))
        for m, hint in first.values():
            ids = torch.full((m, TOPK), -1, dtype=torch.int32, device=dev)
            tw = torch.zeros((m, TOPK), dtype=torch.float32, device=dev)
            if not self.shared_expert:
                self(torch.zeros((m, H), dtype=torch.bfloat16, device=dev), None, w, tw, ids, rows_hint=hint)
            self(torch.zeros((m, H), dtype=torch.float8_e4m3fn, device=dev),
                 torch.zeros((m, H // 32), dtype=torch.uint8, device=dev),
                 w if self.runs_shared_expert(w, m, hint) else w.routed(), tw, ids, rows_hint=hint)
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)

    def __call__(self, x, x_scales, w: ExpertWeights, topk_weights, topk_ids, out=None, rows_hint=None):
        """The routed experts of this rank's ``m`` tokens over the experts of every rank: bf16 ``[m, 5120]``.
        ``x``: bf16 ``[m, 5120]`` (quantized in the dispatch) or MXFP8 e4m3 with its e8m0 ``x_scales`` ``[m, 160]``;
        ``topk_ids`` ``[m, 6]`` int32 physical expert ids, rank-major (an id outside [0, epr * world) is not routed),
        ``topk_weights`` FP32. Every rank calls it once per layer, idle ranks with ``m`` = 0 included. ``rows_hint``: a
        token count the tiles are sized for at least (a rank receives about ``6 x`` the mean count over the ranks).
        ``w.shared_expert`` (``shared_expert=True``, MXFP8 ``x``, where ``runs_shared_expert`` holds): the output also
        holds the shared expert of every token. ``fp4_dispatch``: a ``rows_hint`` above ``FP4_DISPATCH_HINT`` sends the
        routed rows as MXFP4; every rank passes the same hint."""
        m = x.shape[0]
        assert 0 <= m <= MAX_TOKENS and x.shape[1] == H
        quant_in = x.dtype == torch.bfloat16
        if quant_in and self.shared_expert:
            raise ValueError("a shared-expert pool takes MXFP8 rows only; use a pool without the shared expert for "
                             "bf16 input")
        dev = x.device
        sized = sized_tokens(m, rows_hint)
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = config_for(sized)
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
            if self.shared_split and bm > SHARED_MAX_BM:  # (smaller shared blocks than the launch's)
                kwargs["shared_split"] = True
        if self.fp8_return and _mxfp8_return(bm, sized):
            kwargs["retfp8"] = True
            if self.reg_epilogue and bm == 64 and self.fp4_dispatch and _fp4_call(rows_hint):  # REG_EPILOGUE
                kwargs["reg_epi"] = True
        if self.record_decode and bm == 64 and self.fp4_dispatch and _fp4_call(rows_hint):  # RECORD_DECODE
            kwargs["dec_rec"] = True
        if _tile_major(sized):
            kwargs["tile_major"] = True
        if self.fp4_dispatch and _fp4_call(rows_hint):
            assert bm >= 64
            kwargs["a4"] = True
            if self.mixed_blocks and _mix_call(sized, True):
                kwargs["mix"] = True
            if self.fp4_gemm2:
                kwargs["a4g2"] = True
                if bm == 128:
                    nb2 = A4G2_NB2_128
        if self.early_claims and bm == 64:
            kwargs["early_claims"] = True
        fn = compile_fused(world=self.world, epr=self.epr, nd=ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1,
                           tn2=tn2, pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=quant_in, **kwargs)
        _run_compiled(fn, x.view(-1) if quant_in else x.view(torch.uint8).view(-1), xs, tid, tw, w.w13.view(-1),
                      w.w13_scale.view(-1), self.q, self.s, w.w2.view(-1), w.w2_scale.view(-1), out, self.loc,
                      self.ready, self.rank, m, self._rows, *self.pool_addrs, *self.ctl_addrs,
                      torch.cuda.current_stream())
        return out[:m]
