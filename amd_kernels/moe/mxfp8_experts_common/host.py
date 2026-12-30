# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP8 routed experts (e4m3 weights, 1 x 32 e8m0 scales, SwiGLU without a clamp): the fused expert-parallel
MoE (dispatch, both GEMMs and combine in one launch per rank), routed by (ranks, hidden, intermediate, top_k)
(``_FUSED_EP``)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes, first, prepare

_FUSED_EP = Routes(
    "mxfp8_expert_parallel",
    {(8, 6144, 2048, 8): "amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8"},
    ("ranks", "hidden", "inter", "top_k"),
)
_EP_OP = _FUSED_EP.op


def mxfp8_expert_parallel_shapes() -> frozenset:
    """(world, hidden, per-expert intermediate, top_k) keys."""
    return _FUSED_EP.shapes()


def mxfp8_expert_parallel_blocker(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                  experts_per_rank: int = 32, max_tokens: int = 512,
                                  shared_expert: bool = False,
                                  clamp_limit: float | None = None) -> str | None:  # fmt: skip
    """None when the fused EP MoE serves this layer on one node for up to ``max_tokens`` rows per rank (at most the
    package's measured ``MAX_ROWS``). A collective: decide it the same on every rank (from the global maximum of
    tokens per rank), or the ranks that run it wait for the ones that do not. ``shared_expert``: also the layer's
    MXFP8 shared expert (at most ``NE_MAX - 1`` local experts, MXFP8 rows only). ``clamp_limit``: the layer's SwiGLU
    clamp; the experts compute ``silu(gate) * up`` without one, so any limit is declined, and a caller whose model can
    set one must pass it."""
    key = (world, hidden, inter, top_k)
    reason = _FUSED_EP.blocker(key)
    if reason is not None:
        return reason
    if not routes.available():
        return f"{_EP_OP}: needs gfx950 with FlyDSL"
    host = _FUSED_EP.package(key).host
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    ne_max = host.NE_MAX - int(shared_expert)  # the shared expert takes one expert slot
    return first(
        None if cus == host.BLOCKS else f"{_EP_OP}: {cus} compute units (needs {host.BLOCKS})",
        None if clamp_limit is None else f"{_EP_OP}: SwiGLU clamp {clamp_limit} (the experts do not clamp)",
        None if 1 <= experts_per_rank <= ne_max else f"{_EP_OP}: {experts_per_rank} experts per rank outside "
        f"1..{ne_max}",
        None if max_tokens <= host.MAX_ROWS else f"{_EP_OP}: {max_tokens} tokens per rank above {host.MAX_ROWS}",
    )


def mxfp8_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                          experts_per_rank: int = 32, max_tokens: int = 512, shared_expert: bool = False):  # fmt: skip
    """One rank's fused EP MoE (IPC pool, control words, scratch): a collective, created on every rank before graph
    capture, one per process for every layer. ``ep(x, x_scales, w, topk_weights, topk_ids, out=None,
    rows_hint=None)`` runs a layer (``w`` from ``mxfp8_fused_ep_expert_weights``); every rank calls every layer (an
    idle rank with 0 rows), one call in flight per device; ``ep.warm_up(w)`` compiles every token tier (a
    collective). Ranks with different token counts pass the same ``rows_hint`` (e.g. the largest count)."""
    key = (world, hidden, inter, top_k)
    kw = {"shared_expert": True} if shared_expert else {}
    return _FUSED_EP.package(key).ExpertParallel(rank, world, group, device, epr=experts_per_rank, **kw)


def prepare_mxfp8_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                  experts_per_rank: int = 32, max_tokens: int = 512,
                                  shared_expert: bool = False, clamp_limit: float | None = None):  # fmt: skip
    """``mxfp8_expert_parallel``'s object, or the reason the fused EP MoE does not serve this layer (a collective:
    every rank gets the same answer from the same arguments)."""
    kw = dict(hidden=hidden, inter=inter, top_k=top_k, experts_per_rank=experts_per_rank, max_tokens=max_tokens,
              shared_expert=shared_expert)
    return prepare(mxfp8_expert_parallel_blocker(rank, world, group, device, clamp_limit=clamp_limit, **kw),
                   lambda: mxfp8_expert_parallel(rank, world, group, device, **kw))


def mxfp8_fused_ep_expert_weights(w13, w13_scale, w2, w2_scale, *, world: int, top_k: int, shuffled: bool = False,
                                  shared_expert=None):  # fmt: skip
    """One layer's local experts in the fused EP kernel's layouts, from the row-major checkpoint layouts (e4m3 w13
    ``[experts, 2 I, H]`` gate rows then up rows, w2 ``[experts, H, I]``, e8m0 scales ``[experts, 2 I, H / 32]`` and
    ``[experts, H, I / 32]``); once, before graph capture. With ``shuffled``: from AITER's MXFP8 preshuffled tensors
    (``aiter.ops.shuffle``, gate/up-interleaved w13), the same bytes, used as they are (uint8 views, no copy).
    ``shared_expert`` (always row-major): followed by the layer's MXFP8 shared
    expert ``(w13, w13_scale, w2, w2_scale)`` in the same layouts, in new tensors that also hold a copy of the local
    experts (``.routed()`` gives views of them); ``mxfp8_expert_parallel(shared_expert=True)`` runs it."""
    key = (world, w13.shape[2], w13.shape[1] // 2, top_k)
    weights = _FUSED_EP.package(key).ExpertWeights
    parts = (w13, w13_scale, w2, w2_scale)
    w = weights(*(t.view(torch.uint8) for t in parts)) if shuffled else weights.from_row_major(*parts)
    return w if shared_expert is None else w.with_shared_expert(*shared_expert)
