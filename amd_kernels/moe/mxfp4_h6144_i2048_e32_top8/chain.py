# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP4 routed MoE H6144 I2048 E32 top8 + MXFP8 shared expert, row-count dispatch:
bm16 small tiles, bm16/32/64/128 LDS-ring fast tiles, then the 128- or 256-row persistent prefill chain."""

from dataclasses import dataclass

import torch

from amd_kernels.warm_up import entry

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741
SMALL_MAX = 32
FAST32_MAX = 80
FAST64_MAX = 300
FAST128_MAX = 448
PREFILL128_MAX = 1536
MAX_TOKENS = 87381

SWIGLU = "standard"  # silu(g) * u


@dataclass
class MoeWeights:
    """Router (FP32 [E, H]), correction bias [E], routed MXFP4 weights in kernel layouts and
    the MXFP8 shared expert. Built once by ``from_row_major`` before graph capture."""

    router_weight: torch.Tensor
    correction_bias: torch.Tensor
    w13: torch.Tensor
    w13_prefill: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    routed_scaling_factor: float = 2.5
    shared_weights: object | None = None

    @classmethod
    def from_row_major(cls, router_weight, correction_bias, w13, w13_scale, w2, w2_scale, *, shared=None,
                       routed_scaling_factor=2.5):
        from aiter.ops.shuffle import shuffle_weight
        from aiter.utility.fp4_utils import e8m0_shuffle
        from .layout import w13_layout, w2_layout
        from .gemm1_prefill import interleave_w13_scales

        e = w13.shape[0]
        s13 = e8m0_shuffle(w13_scale.view(torch.uint8).reshape(e * 2 * I, -1)).view(torch.uint8).view(e, 2 * I, -1)
        s2 = e8m0_shuffle(w2_scale.view(torch.uint8).reshape(e * H, -1)).view(torch.uint8).view(e, H, -1)
        w13p = shuffle_weight(w13.view(torch.uint8), layout=(16, 16))
        w2s = w2_layout(w2.view(torch.uint8))
        return cls(
            router_weight=router_weight.float().contiguous(),
            correction_bias=correction_bias.float().contiguous(),
            w13=w13_layout(w13.view(torch.uint8)),
            w13_prefill=w13p,
            w13_scale=interleave_w13_scales(s13).view(torch.uint8).contiguous(),
            w2=w2s,
            w2_scale=s2,
            routed_scaling_factor=float(routed_scaling_factor),
            shared_weights=shared,
        )


def small_config_for(n):
    """(GEMM1 K-waves, block rows) of the small-tile path (16-row blocks to 96 rows)."""
    return 4, 16


def unsupported_reason(w13, w13_scale, w2, w2_scale, shared_w13, shared_s13, shared_w2, shared_s2, swiglu=SWIGLU):
    """None when the checkpoint-layout tensors fit this package, else why not."""
    if swiglu != SWIGLU:
        return f"needs {SWIGLU} SwiGLU, got {swiglu!r}"
    for name, t, shape, dtype in (
        ("w13", w13, (E, 2 * I, H // 2), torch.uint8),
        ("w13_scale", w13_scale, (E, 2 * I, H // 32), torch.uint8),
        ("w2", w2, (E, H, I // 2), torch.uint8),
        ("w2_scale", w2_scale, (E, H, I // 32), torch.uint8),
        ("shared w13", shared_w13, (2 * I, H), torch.float8_e4m3fn),
        ("shared w13 scale", shared_s13, (2 * I, H // 32), None),
        ("shared w2", shared_w2, (H, I), torch.float8_e4m3fn),
        ("shared w2 scale", shared_s2, (H, I // 32), None),
    ):
        if t is None or tuple(t.shape) != shape or (dtype is not None and t.dtype != dtype):
            got = None if t is None else (tuple(t.shape), t.dtype)
            return f"{name}: needs {shape} {dtype or 'e8m0'}, got {got}"
    return None


def route(x: torch.Tensor, w: MoeWeights):
    """Sigmoid top-8 with correction bias, normalized and scaled by routed_scaling_factor."""
    logits = torch.nn.functional.linear(x.float(), w.router_weight)
    scores = torch.sigmoid(logits)
    choice = scores + w.correction_bias
    ids = torch.topk(choice, TOPK, dim=-1, sorted=True).indices
    chosen = torch.gather(scores, 1, ids)
    wt = (chosen / chosen.sum(-1, keepdim=True)) * w.routed_scaling_factor
    return wt.float().contiguous(), ids.int().contiguous()


def _small_routed(x, w, wt, ids):
    from .quant import mxfp4_quant
    from .sort_a16w4 import moe_sort_a16w4
    from .gemm1_small import compile_gemm1_launch
    from .gemm2_fast import compile_gemm2_fast
    from .common.launch import _run_compiled

    n = x.shape[0]
    kw, bm = small_config_for(n)
    xq, xs = mxfp4_quant(x)
    sorted_ids, sorted_w, sorted_eids, num_valid = moe_sort_a16w4(ids, wt, E, bm)
    rows = sorted_ids.numel()
    q = torch.empty((rows, I // 2), dtype=torch.uint8, device=x.device)
    s = torch.empty((rows, I // 32), dtype=torch.uint8, device=x.device)
    out = torch.empty((n, TOPK, H), dtype=torch.bfloat16, device=x.device)
    stream = torch.cuda.current_stream()
    _run_compiled(compile_gemm1_launch(kw=kw, pf=3, bm=bm), xq.view(-1), xs.view(-1), w.w13.view(-1),
                  w.w13_scale.view(-1), q.view(-1), s.view(-1), sorted_ids, sorted_eids, num_valid, n, rows, stream)
    _run_compiled(compile_gemm2_fast(tn=256, pf=2, bm=bm, nbuf=3, nwv=4, hot=True),
                  q.view(-1), s.view(-1), w.w2.view(-1), w.w2_scale.view(-1),
                  out.view(-1), sorted_ids, sorted_w, sorted_eids, num_valid, n, rows, stream)
    return out


def fast_config_for(n):
    """Row block size of the fast LDS-ring path."""
    if n <= FAST32_MAX:
        return 32
    if n <= FAST64_MAX:
        return 64
    return 128


def _fast_routed(x, w, wt, ids, bm):
    from .quant import mxfp4_quant
    from .gemm1_fast import compile_gemm1_fast
    from .gemm2_fast import compile_gemm2_fast
    from .common.launch import _get_sort, _run_compiled
    from .common.sort import SortBuffers

    n = x.shape[0]
    dev = x.device
    xq, xs = mxfp4_quant(x)
    if bm <= 64 and n <= 640:
        from .sort_a16w4 import moe_sort_a16w4
        sorted_ids, sorted_w, sorted_eids, num_valid = moe_sort_a16w4(ids, wt, E, bm)
    else:
        b = SortBuffers.allocate(n, E, TOPK, bm, dev)
        _run_compiled(_get_sort(E, TOPK, bm),
                      *b.launch_args(ids.to(torch.int32).contiguous(), wt.contiguous(), n))
        sorted_ids, sorted_w, sorted_eids, num_valid = b.sorted_ids, b.sorted_weights, b.sorted_expert_ids, b.num_valid_ids
    rows = sorted_ids.numel()
    q = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    s = torch.empty((rows, I // 32), dtype=torch.uint8, device=dev)
    out = torch.empty((n, TOPK, H), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream()
    _run_compiled(compile_gemm1_fast(pf=3, bm=bm, ni=2, nbuf=3, nwv=4, hot=True),
                  xq.view(-1), xs.view(-1), w.w13.view(-1), w.w13_scale.view(-1),
                  q.view(-1), s.view(-1), sorted_ids, sorted_eids, num_valid, n, rows, stream)
    _run_compiled(compile_gemm2_fast(tn=256, pf=2, bm=bm, nbuf=3, nwv=4, hot=True),
                  q.view(-1), s.view(-1), w.w2.view(-1), w.w2_scale.view(-1),
                  out.view(-1), sorted_ids, sorted_w, sorted_eids, num_valid, n, rows, stream)
    return out


def mxfp4_moe_routed(x, w, *, topk_weights=None, topk_ids=None):
    """Routed experts only -> BF16 partials [n, TOPK, H] (routing weights included)."""
    if topk_weights is None or topk_ids is None:
        topk_weights, topk_ids = route(x, w)
    n = x.shape[0]
    if n <= SMALL_MAX:
        return _small_routed(x, w, topk_weights, topk_ids)
    if n <= FAST128_MAX:
        return _fast_routed(x, w, topk_weights, topk_ids, fast_config_for(n))
    from .prefill import mxfp4_moe_prefill_routed
    return mxfp4_moe_prefill_routed(x, w, topk_weights, topk_ids,
                                    block_m=128 if n <= PREFILL128_MAX else 256)


def mxfp4_moe(x, w, *, return_partials=False):
    """Normed BF16 [M, 6144] -> BF16 [M, 6144], or (routed slots [M, 8, 6144], shared [M, 6144])."""
    if w.shared_weights is None:
        raise ValueError("needs MoeWeights with the shared expert")
    n = x.shape[0]
    if x.ndim != 2 or x.shape[1] != H or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("expected contiguous BF16 [M, 6144]")
    if not 0 < n <= MAX_TOKENS:
        raise ValueError(f"unsupported token count {n}")
    from .shared import shared_expert_forward
    from .reduce import reduce_slots
    wt, ids = route(x, w)
    parts = mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    shared = shared_expert_forward(x, w.shared_weights)
    if return_partials:
        return parts, shared
    return reduce_slots(parts, shared)


WARM_UP_TOKENS = (1, 17, 64, 65, 96, 160, 256, 257, 320, 1025, 2048, 8192)


def _mode(x, w, *, return_partials=False):
    return (w.shared_weights is not None, bool(return_partials))


def _inputs(mode, n, x, w, *, return_partials=False):
    return (torch.zeros((n, H), device=w.router_weight.device, dtype=torch.bfloat16), w), {"return_partials": return_partials}


mxfp4_moe = entry("moe/mxfp4_h6144_i2048_e32_top8", mode=_mode, sizes=lambda mode: WARM_UP_TOKENS,
                  inputs=_inputs)(mxfp4_moe)


def warm_up_mxfp4_moe(w, *, partials=False):
    """Warm every variant of the BF16-input reduced mode (and partials with ``partials``)."""
    with torch.inference_mode():
        for p in ((False, True) if partials else (False,)):
            x = torch.zeros((1, H), device=w.router_weight.device, dtype=torch.bfloat16)
            mxfp4_moe(x, w, return_partials=p)
    torch.cuda.synchronize(w.router_weight.device)
    torch.cuda.empty_cache()
