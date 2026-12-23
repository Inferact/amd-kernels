# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 routed MoE H6144 I2048 E32 top8 with optional MXFP8 shared expert (GLM-5.4 EP8 rank block)."""

from dataclasses import dataclass

import torch

from amd_kernels.warm_up import entry

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741
SMALL_MAX = 32
FAST32_MAX = 80
FAST64_MAX = 300
MAX_TOKENS = 87381
SWIGLU = "standard"


@dataclass
class MoeWeights:
    router_weight: torch.Tensor
    correction_bias: torch.Tensor
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    routed_scaling_factor: float = 2.5
    shared_weights: object | None = None

    @classmethod
    def from_row_major(cls, router_weight, correction_bias, w13, w13_scale, w2, w2_scale, *, shared=None,
                       routed_scaling_factor=2.5):
        from .layout import w13_layout, w13_scale_layout, w2_layout, w2_scale_layout
        w13u = w13.view(torch.uint8).contiguous()
        w2u = w2.view(torch.uint8).contiguous()
        s13u = w13_scale.view(torch.uint8).contiguous()
        s2u = w2_scale.view(torch.uint8).contiguous()
        return cls(
            router_weight=router_weight.float().contiguous(),
            correction_bias=correction_bias.float().contiguous(),
            w13=w13_layout(w13u),
            w13_scale=w13_scale_layout(s13u),
            w2=w2_layout(w2u),
            w2_scale=w2_scale_layout(s2u),
            routed_scaling_factor=float(routed_scaling_factor),
            shared_weights=shared,
        )


def unsupported_reason(w13, w13_scale, w2, w2_scale, shared_w13, shared_s13, shared_w2, shared_s2, swiglu=SWIGLU):
    if swiglu != SWIGLU:
        return f"needs {SWIGLU} SwiGLU, got {swiglu!r}"
    for name, t, shape in (
        ("w13", w13, (E, 2 * I, H)),
        ("w13_scale", w13_scale, (E, 2 * I, H // 32)),
        ("w2", w2, (E, H, I)),
        ("w2_scale", w2_scale, (E, H, I // 32)),
    ):
        if t is None or tuple(t.shape) != shape:
            return f"{name}: needs {shape}, got {None if t is None else tuple(t.shape)}"
    return None


def route(x: torch.Tensor, w: MoeWeights):
    logits = torch.nn.functional.linear(x.float(), w.router_weight)
    scores = torch.sigmoid(logits)
    choice = scores + w.correction_bias
    ids = torch.topk(choice, TOPK, dim=-1, sorted=True).indices
    chosen = torch.gather(scores, 1, ids)
    wt = (chosen / chosen.sum(-1, keepdim=True)) * w.routed_scaling_factor
    return wt.float().contiguous(), ids.int().contiguous()


def _small_routed(x, w, wt, ids, *, skip_invalid=False, expert_map=None, x_quant=None):
    from .quant import mxfp8_quant
    from .sort_a16w4 import moe_sort_a16w4
    from .gemm1_small import compile_gemm1_launch
    from .gemm2_small import compile_gemm2_launch
    from .common.launch import _run_compiled

    bm = 16
    if x_quant is not None:
        xq, xs = x_quant
        n = xq.shape[0]
        dev = xq.device
    else:
        n = x.shape[0]
        dev = x.device
        xq, xs = mxfp8_quant(x)
    sorted_ids, sorted_w, sorted_eids, num_valid = moe_sort_a16w4(
        ids, wt, E, bm, skip_invalid=skip_invalid, expert_map=expert_map)
    rows = sorted_ids.numel()
    q = torch.empty((rows, I), dtype=torch.uint8, device=dev)
    s = torch.empty((rows, I // 32), dtype=torch.uint8, device=dev)
    out = torch.empty((n, TOPK, H), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream()
    _run_compiled(compile_gemm1_launch(kw=4, pf=4, bm=bm), xq.view(-1), xs.view(-1),
                  w.w13.view(-1), w.w13_scale.view(-1), q.view(-1), s.view(-1),
                  sorted_ids, sorted_eids, num_valid, n, rows, stream)
    # EP sparse local slots at 12..27 tokens favor the wider tn512 tile (fewer blocks, same
    # bytes); non-EP/uniform tokens keep tn128.
    tn = 512 if expert_map is not None and 12 <= n <= 27 else 128
    _run_compiled(compile_gemm2_launch(tn=tn, bm=bm, pf=2 if tn == 512 else 3),
                  q.view(-1), s.view(-1),
                  w.w2.view(-1), w.w2_scale.view(-1), out.view(-1),
                  sorted_ids, sorted_w, sorted_eids, num_valid, n, rows, stream)
    return out


def fast_config_for(n):
    if n <= FAST32_MAX:
        return 32
    if n <= FAST64_MAX:
        return 64
    return 128


def sparse_config_for(n):
    """Row block for local-slot ERouting: expected valid pairs ~n, so n/32 per expert."""
    if n <= 640:
        return 32
    if n <= 1280:
        return 64
    return 128


def _fast_routed(x, w, wt, ids, bm, *, skip_invalid=False, expert_map=None, x_quant=None):
    from .quant import mxfp8_quant
    from .gemm1_fast import compile_gemm1_fast
    from .gemm2_fast import compile_gemm2_fast
    from .common.launch import _get_sort, _run_compiled
    from .common.sort import SortBuffers

    if x_quant is not None:
        xq, xs = x_quant
        n = xq.shape[0]
        dev = xq.device
    else:
        n = x.shape[0]
        dev = x.device
        xq, xs = mxfp8_quant(x)
    if bm <= 64 and n <= 640:
        from .sort_a16w4 import moe_sort_a16w4
        sorted_ids, sorted_w, sorted_eids, num_valid = moe_sort_a16w4(
            ids, wt, E, bm, skip_invalid=skip_invalid, expert_map=expert_map)
    else:
        b = SortBuffers.allocate(n, E, TOPK, bm, dev)
        _run_compiled(_get_sort(E, TOPK, bm, skip_invalid=skip_invalid,
                                map_ids=expert_map is not None),
                      *b.launch_args(ids.to(torch.int32).contiguous(), wt.contiguous(), n,
                                     expert_map=expert_map))
        sorted_ids, sorted_w, sorted_eids, num_valid = b.sorted_ids, b.sorted_weights, b.sorted_expert_ids, b.num_valid_ids
    rows = sorted_ids.numel()
    q = torch.empty((rows, I), dtype=torch.uint8, device=dev)
    s = torch.empty((rows, I // 32), dtype=torch.uint8, device=dev)
    out = torch.empty((n, TOPK, H), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream()
    _run_compiled(compile_gemm1_fast(pf=3 if bm == 32 else 2, bm=bm, ni=2, nbuf=3,
                                     nwv=2 if bm == 32 else 4, hot=False,
                                     gu_interleave=True),
                  xq.view(-1), xs.view(-1), w.w13.view(-1), w.w13_scale.view(-1),
                  q.view(-1), s.view(-1), sorted_ids, sorted_eids, num_valid, n, rows, stream)
    # Large prefill rows favor the wider tn256 GEMM2 tile (fewer CTAs, better weight reuse).
    tn = 256 if n >= 4096 else 128
    _run_compiled(compile_gemm2_fast(tn=tn, pf=2, bm=bm, nbuf=3, nwv=4, hot=False),
                  q.view(-1), s.view(-1), w.w2.view(-1), w.w2_scale.view(-1),
                  out.view(-1), sorted_ids, sorted_w, sorted_eids, num_valid, n, rows, stream)
    return out


def mxfp8_moe_routed(x, w, *, topk_weights=None, topk_ids=None):
    if topk_weights is None or topk_ids is None:
        topk_weights, topk_ids = route(x, w)
    n = x.shape[0]
    if n <= SMALL_MAX:
        return _small_routed(x, w, topk_weights, topk_ids)
    return _fast_routed(x, w, topk_weights, topk_ids, fast_config_for(n))


def mxfp8_moe(x, w, *, return_partials=False):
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
    parts = mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    shared = shared_expert_forward(x, w.shared_weights)
    if return_partials:
        return parts, shared
    return reduce_slots(parts, shared)


def mxfp8_moe_local(x, w, *, topk_weights, topk_ids, expert_map=None, out=None, x_quant=None):
    """Sparse local top-8 routed MoE: slots not mapped to [0, E) are dropped before sort/GEMM/reduce.

    Without ``expert_map``, topk_ids are local expert ids (negative/out-of-range dropped). With
    ``expert_map`` (global E ids -> local id or < 0), topk_ids are global ids and mapping happens
    inside the sort and reduce kernels (no separate id-map launch). Writes BF16 [M, H] into
    ``out`` when given. If ``x_quant=(xq, xs)`` is supplied, skips BF16->MXFP8 quantization.
    """
    n = x_quant[0].shape[0] if x_quant is not None else x.shape[0]
    dev = x_quant[0].device if x_quant is not None else x.device
    wt = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()
    ids = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.int().contiguous()
    if n == 0:
        if out is None:
            out = torch.empty((0, H), dtype=torch.bfloat16, device=dev)
        return out
    if expert_map is not None:
        expert_map = expert_map if (expert_map.dtype == torch.int32 and expert_map.is_contiguous() and expert_map.ndim == 1) else expert_map.int().contiguous().view(-1)
    if n <= SMALL_MAX:
        parts = _small_routed(x, w, wt, ids, skip_invalid=True, expert_map=expert_map, x_quant=x_quant)
    else:
        parts = _fast_routed(x, w, wt, ids, sparse_config_for(n), skip_invalid=True,
                             expert_map=expert_map, x_quant=x_quant)
    from .reduce import reduce_slots_masked
    return reduce_slots_masked(parts, ids, out=out, expert_map=expert_map)


WARM_UP_TOKENS = (1, 17, 64, 65, 160, 256, 320, 400, 512, 640, 641, 1025, 1281, 2048, 8192)


def _mode(x, w, *, return_partials=False):
    return (w.shared_weights is not None, bool(return_partials))


def _inputs(mode, n, x, w, *, return_partials=False):
    return (torch.zeros((n, H), device=w.router_weight.device, dtype=torch.bfloat16), w), {"return_partials": return_partials}


mxfp8_moe = entry("moe/mxfp8_h6144_i2048_e32_top8", mode=_mode, sizes=lambda mode: WARM_UP_TOKENS,
                  inputs=_inputs)(mxfp8_moe)


def _mode_local(x, w, *, topk_weights, topk_ids, expert_map=None, out=None, x_quant=None):
    return (expert_map is not None,)


def _inputs_local(mode, n, x, w, *, topk_weights=None, topk_ids=None, expert_map=None, out=None, x_quant=None):
    dev = x_quant[0].device if x_quant is not None else x.device
    kwargs = {
        "topk_weights": torch.zeros((n, TOPK), device=dev, dtype=torch.float32),
        "topk_ids": torch.zeros((n, TOPK), device=dev, dtype=torch.int32),
    }
    if mode[0]:
        kwargs["expert_map"] = expert_map if expert_map is not None else torch.zeros(
            (256,), device=dev, dtype=torch.int32)
    return (torch.zeros((n, H), device=dev, dtype=torch.bfloat16), w), kwargs


mxfp8_moe_local = entry("moe/mxfp8_h6144_i2048_e32_top8_local", mode=_mode_local,
                        sizes=lambda mode: WARM_UP_TOKENS, inputs=_inputs_local)(mxfp8_moe_local)


def warm_up_mxfp8_moe(w, *, partials=False, local=False):
    """Warm every variant of the BF16-input reduced mode (and partials / sparse local mode)."""
    with torch.inference_mode():
        for p in ((False, True) if partials else (False,)):
            x = torch.zeros((1, H), device=w.router_weight.device, dtype=torch.bfloat16)
            mxfp8_moe(x, w, return_partials=p)
        if local:
            x = torch.zeros((1, H), device=w.router_weight.device, dtype=torch.bfloat16)
            zeros = torch.zeros((1, TOPK), device=w.router_weight.device, dtype=torch.int32)
            mxfp8_moe_local(x, w, topk_weights=zeros.float(), topk_ids=zeros)
            emap = torch.zeros((256,), device=w.router_weight.device, dtype=torch.int32)
            mxfp8_moe_local(x, w, topk_weights=zeros.float(), topk_ids=zeros, expert_map=emap)
    torch.cuda.synchronize(w.router_weight.device)
    torch.cuda.empty_cache()
