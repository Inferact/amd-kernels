# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP4 routed experts: one rank's experts, routed by (hidden, per-rank intermediate, top_k) (``_ROUTES``),
and the fused expert-parallel MoE (dispatch, both GEMMs and combine in one launch per rank), routed by (ranks,
hidden, intermediate, top_k) (``_FUSED_EP``)."""

import torch

from amd_kernels.routes import Routes, first, prepare

_ROUTES = Routes(
    "mxfp4_experts",
    {
        (5120, 2304, 6): "amd_kernels.moe.mxfp4_h5120_i2304_e48_top6",
        (5120, 2304, 3): "amd_kernels.moe.mxfp4_h5120_i2304_e16_top3",
    },
    ("hidden", "inter", "top_k"),
)
_FUSED_EP = Routes(
    "expert_parallel",
    {
        (8, 5120, 2304, 6): "amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8",
        (8, 5120, 2304, 3): "amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8",
    },
    ("ranks", "hidden", "inter", "top_k"),
)


def mxfp4_experts_shapes() -> frozenset:
    """(hidden, per-rank intermediate, top_k) keys."""
    return _ROUTES.shapes()


def _experts_static(hidden: int, inter: int, local_experts: int, top_k: int, tokens: int) -> str | None:
    key = (hidden, inter, top_k)
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    host = _ROUTES.package(key).host
    return first(
        None if 1 <= local_experts <= host.NE_MAX else f"mxfp4_experts: {local_experts} local experts outside "
        f"1..{host.NE_MAX}",
        None if tokens <= host.MAX_TOKENS else f"mxfp4_experts: {tokens} tokens above {host.MAX_TOKENS}",
    )


def _expert_weights(pkg, w13, w13_scale, w2, w2_scale, shuffled: bool):
    if not shuffled:
        return pkg.ExpertWeights.from_row_major(w13, w13_scale, w2, w2_scale)
    u8 = torch.uint8
    return pkg.ExpertWeights(w13.view(u8), w13_scale.view(u8), w2.view(u8), w2_scale.view(u8))


def _weights_key(w):
    return _ROUTES.owner(type(w))


def mxfp4_experts_blocker(x, x_scales, w, topk_weights, topk_ids, **kwargs) -> str | None:
    """None when a package serves this call of one rank's routed experts (``w`` from ``mxfp4_expert_weights``)."""
    key = _weights_key(w)
    if key is None:
        return f"mxfp4_experts: weights {type(w).__name__} not built by mxfp4_expert_weights"
    return _experts_static(key[0], key[1], w.n_experts, key[2], x.shape[0])


def mxfp4_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, hidden: int | None = None,
                         inter: int | None = None, shuffled: bool = False):  # fmt: skip
    """One layer's local experts in the kernel layouts; once, before graph capture. From the row-major checkpoint
    layouts (w13 [experts, 2 I, H / 2], w2 [experts, H, I / 2] packed FP4 with e8m0 scales), or with ``shuffled`` the
    tensors as they are (no copy): AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` bytes."""
    key = (hidden or 2 * w13.shape[2], inter or w13.shape[1] // 2, top_k)
    return _expert_weights(_ROUTES.package(key), w13, w13_scale, w2, w2_scale, shuffled)


def prepare_mxfp4_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, hidden: int | None = None,
                                 inter: int | None = None, shuffled: bool = False, tokens: int = 1):  # fmt: skip
    """``mxfp4_expert_weights``, or the reason no package serves these experts for up to ``tokens`` rows."""
    hidden, inter = hidden or 2 * w13.shape[2], inter or w13.shape[1] // 2
    return prepare(_experts_static(hidden, inter, w13.shape[0], top_k, tokens),
                   lambda: mxfp4_expert_weights(w13, w13_scale, w2, w2_scale, top_k, hidden=hidden, inter=inter,
                                                shuffled=shuffled))


def mxfp4_experts(x, x_scales, w, topk_weights, topk_ids, **kwargs):
    """The routed experts' weighted sum of each row; ``w`` from ``mxfp4_expert_weights`` (it names the package);
    as the shape package's ``mxfp4_experts``."""
    key = _weights_key(w)
    if key is None:
        raise ValueError(f"mxfp4_experts: weights {type(w).__name__} not built by mxfp4_expert_weights")
    return _ROUTES.package(key).mxfp4_experts(x, x_scales, w, topk_weights, topk_ids, **kwargs)


def expert_parallel_shapes() -> frozenset:
    """(world, hidden, per-expert intermediate, top_k) keys."""
    return _FUSED_EP.shapes()


def _ep_static(world: int, hidden: int, inter: int, top_k: int, experts_per_rank: int, max_tokens: int,
               shared_expert: bool = False, fp8_return: bool = False, fp4_dispatch: bool = False,
               shared_split: bool = False, fp4_gemm2: bool = False, reg_epilogue: bool = False,
               record_decode: bool = False, early_claims: bool = False,
               mixed_blocks: bool = False) -> str | None:  # fmt: skip
    key = (world, hidden, inter, top_k)
    reason = _FUSED_EP.blocker(key)
    if reason is not None:
        return reason
    host = _FUSED_EP.package(key).host
    ne_max = host.NE_MAX - int(shared_expert)  # the shared expert takes one expert slot
    return first(
        None if not shared_expert or hasattr(host, "SHARED_TOKENS") else f"expert_parallel: no shared expert for {key}",
        None if not fp8_return or hasattr(host, "FP8_RETURN_BM") else f"expert_parallel: no MXFP8 return for {key}",
        None if not fp4_dispatch or hasattr(host, "FP4_DISPATCH_HINT")
        else f"expert_parallel: no MXFP4 dispatch for {key}",
        None if not fp4_gemm2 or fp4_dispatch and hasattr(host, "A4G2_NB2_128")
        else f"expert_parallel: no FP4 x FP4 GEMM2 for {key}" + ("" if fp4_dispatch else " without fp4_dispatch"),
        None if not reg_epilogue or fp8_return and hasattr(host, "REG_EPILOGUE")
        else f"expert_parallel: no register MXFP8 return epilogue for {key}"
        + ("" if fp8_return else " without fp8_return"),
        None if not record_decode or hasattr(host, "RECORD_DECODE") else f"expert_parallel: no record decode for {key}",
        None if not shared_split or shared_expert and hasattr(host, "SHARED_SPLIT")
        else f"expert_parallel: no shared GEMM2 split for {key}" + ("" if shared_expert else " without shared_expert"),
        None if not early_claims or hasattr(host, "EARLY_CLAIMS") else f"expert_parallel: no early claims for {key}",
        None if not mixed_blocks or fp4_dispatch and hasattr(host, "MIXED_BLOCKS")
        else f"expert_parallel: no mixed blocks for {key}" + ("" if fp4_dispatch else " without fp4_dispatch"),
        None if 1 <= experts_per_rank <= ne_max else f"expert_parallel: {experts_per_rank} experts per rank "
        f"outside 1..{ne_max}",
        None if max_tokens <= host.MAX_TOKENS else f"expert_parallel: {max_tokens} tokens per rank above "
        f"{host.MAX_TOKENS}",
    )


def expert_parallel_blocker(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                            experts_per_rank: int = 48, max_tokens: int = 1024, shared_expert: bool = False,
                            fp8_return: bool = False, fp4_dispatch: bool = False, shared_split: bool = False,
                            fp4_gemm2: bool = False, reg_epilogue: bool = False, record_decode: bool = False,
                            early_claims: bool = False, mixed_blocks: bool = False) -> str | None:  # fmt: skip
    """None when the fused EP MoE serves this layer on one node for up to ``max_tokens`` rows per rank. A collective:
    decide it the same on every rank (from the global maximum of tokens per rank), or the ranks that run it wait for
    the ones that do not. ``shared_expert``: also the layer's FP8 shared expert (packages with one, at most
    ``NE_MAX - 1`` local experts, MXFP8 rows only); per call it runs where ``ep.runs_shared_expert(w, m, rows_hint)``
    holds (the ranks may differ), other calls pass ``w.routed()``. ``fp8_return``: packages with an MXFP8 return
    (experimental, the same on every rank). ``fp4_dispatch``: packages with an MXFP4 dispatch (experimental, the
    same on every rank). ``fp4_gemm2``: with ``fp4_dispatch``, packages with an FP4 x FP4 GEMM2 (experimental).
    ``shared_split``: with ``shared_expert``, packages that can split the shared expert's GEMM2 tiles over the XCD
    queues (rank-local). ``reg_epilogue``: with ``fp8_return``, packages with the register MXFP8 return epilogue.
    ``record_decode``: packages with the one-record item decode (both bitwise equal to the default, rank-local).
    ``early_claims``: packages whose 64-row tier can claim every record slot at once (rank-local). ``mixed_blocks``:
    with ``fp4_dispatch``, packages with mixed 64- / 128-row blocks (the same on every rank)."""
    return _ep_static(world, hidden, inter, top_k, experts_per_rank, max_tokens, shared_expert, fp8_return,
                      fp4_dispatch, shared_split, fp4_gemm2, reg_epilogue, record_decode, early_claims, mixed_blocks)


def expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                    experts_per_rank: int = 48, max_tokens: int = 1024, shared_expert: bool = False,
                    fp8_return: bool = False, fp4_dispatch: bool = False, shared_split: bool = False,
                    fp4_gemm2: bool = False, reg_epilogue: bool = False, record_decode: bool = False,
                    early_claims: bool = False, mixed_blocks: bool = False):  # fmt: skip
    """One rank's fused EP MoE (IPC pool, control words, scratch): a collective, created on every rank before graph
    capture, one per process for every layer. ``ep(x, x_scales, w, topk_weights, topk_ids, out=None,
    rows_hint=None)`` runs a layer; every rank calls every layer (an idle rank with 0 rows), one call in flight per
    device; ``ep.warm_up(w)`` compiles every token tier (a collective). ``shared_expert``: calls may also run the
    layer's shared expert (``fused_ep_expert_weights(shared_expert=...)``, where
    ``ep.runs_shared_expert(w, m, rows_hint)`` holds). ``fp8_return`` (experimental, the same on every rank): the
    package's calls that support it return the routed rows as MXFP8 (the ``ExpertParallel`` keyword).
    ``fp4_dispatch`` (experimental, the same on every rank): the package's calls that support it (with the same
    ``rows_hint`` on every rank) send the routed rows as MXFP4 (the ``ExpertParallel`` keyword). ``fp4_gemm2``
    (experimental, with ``fp4_dispatch``): those calls also run the routed GEMM2 as FP4 x FP4 on MXFP4 activations
    (the ``ExpertParallel`` keyword; rank-local). ``shared_split`` (rank-local): the 128-row tier's shared GEMM2 tiles
    over the XCD queues (the ``ExpertParallel`` keyword). ``reg_epilogue`` (with ``fp8_return``) and
    ``record_decode``: the register MXFP8 return epilogue and the one-record item decode (the ``ExpertParallel``
    keywords; rank-local, bitwise equal to the default). ``early_claims`` (rank-local): the 64-row tier claims every
    record slot at once (the ``ExpertParallel`` keyword). ``mixed_blocks`` (with ``fp4_dispatch``, the same on every
    rank): mixed 64- / 128-row blocks (the ``ExpertParallel`` keyword)."""
    key = (world, hidden, inter, top_k)
    kw = {"shared_expert": True} if shared_expert else {}
    if fp8_return:
        kw["fp8_return"] = True
    if fp4_dispatch:
        kw["fp4_dispatch"] = True
    if fp4_gemm2:
        kw["fp4_gemm2"] = True
    if shared_split:
        kw["shared_split"] = True
    if reg_epilogue:
        kw["reg_epilogue"] = True
    if record_decode:
        kw["record_decode"] = True
    if early_claims:
        kw["early_claims"] = True
    if mixed_blocks:
        kw["mixed_blocks"] = True
    return _FUSED_EP.package(key).ExpertParallel(rank, world, group, device, epr=experts_per_rank, **kw)


def prepare_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                            experts_per_rank: int = 48, max_tokens: int = 1024, shared_expert: bool = False,
                            fp8_return: bool = False, fp4_dispatch: bool = False, shared_split: bool = False,
                            fp4_gemm2: bool = False, reg_epilogue: bool = False, record_decode: bool = False,
                            early_claims: bool = False, mixed_blocks: bool = False):  # fmt: skip
    """``expert_parallel``'s object, or the reason the fused EP MoE does not serve this layer (a collective: every rank
    gets the same answer from the same arguments)."""
    kw = dict(hidden=hidden, inter=inter, top_k=top_k, experts_per_rank=experts_per_rank, max_tokens=max_tokens,
              shared_expert=shared_expert, fp8_return=fp8_return, fp4_dispatch=fp4_dispatch, shared_split=shared_split,
              fp4_gemm2=fp4_gemm2, reg_epilogue=reg_epilogue, record_decode=record_decode, early_claims=early_claims,
              mixed_blocks=mixed_blocks)
    return prepare(expert_parallel_blocker(rank, world, group, device, **kw),
                   lambda: expert_parallel(rank, world, group, device, **kw))


def fused_ep_expert_weights(w13, w13_scale, w2, w2_scale, *, world: int, top_k: int, hidden: int | None = None,
                            inter: int | None = None, shuffled: bool = False, shared_expert=None):  # fmt: skip
    """One layer's local experts in the fused EP kernel's layouts; the inputs as ``mxfp4_expert_weights`` (with
    ``shuffled``: AITER-shuffled bytes used as they are, no copy). ``shared_expert``: followed by the layer's FP8 shared
    expert ``(w13, w13_scale, w2, w2_scale)`` as the checkpoint holds it, in new tensors that also hold a copy of the
    local experts (``.routed()`` gives views of them); ``expert_parallel(shared_expert=True)`` runs it."""
    key = (world, hidden or 2 * w13.shape[2], inter or w13.shape[1] // 2, top_k)
    w = _expert_weights(_FUSED_EP.package(key), w13, w13_scale, w2, w2_scale, shuffled)
    return w if shared_expert is None else w.with_shared_expert(*shared_expert)
