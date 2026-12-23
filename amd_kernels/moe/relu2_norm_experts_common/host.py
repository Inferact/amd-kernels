# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gate-only ReLU² MXFP4 routed experts with each expert's output RMSNorm before the top-k sum (Amazon Ergo): one
rank's experts, routed by (hidden, per-rank intermediate, top_k) (``_ROUTES``), and the fused expert-parallel MoE
(dispatch, both GEMMs and the normalizing combine in one launch per rank), routed by (ranks, hidden, intermediate,
top_k) (``_FUSED_EP``)."""

import torch

from amd_kernels.routes import Routes, first, prepare

_ROUTES = Routes(
    "relu2_norm_experts",
    {(8192, 4096, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8"},
    ("hidden", "inter", "top_k"),
)
_FUSED_EP = Routes(
    "relu2_norm_expert_parallel",
    {(r, 8192, 4096, 8): "amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8" for r in (2, 4, 8)},
    ("ranks", "hidden", "inter", "top_k"),
)
_OP = _ROUTES.op
_EP_OP = _FUSED_EP.op


def relu2_norm_experts_shapes() -> frozenset:
    """(hidden, per-rank intermediate, top_k) keys."""
    return _ROUTES.shapes()


def _static(hidden: int, inter: int, top_k: int, local_experts: int, tokens: int) -> str | None:
    key = (hidden, inter, top_k)
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    host = _ROUTES.package(key).host
    return first(
        None if 1 <= local_experts <= host.NE_MAX else f"{_OP}: {local_experts} local experts outside 1..{host.NE_MAX}",
        None if 1 <= tokens <= host.MAX_CALL_TOKENS else f"{_OP}: {tokens} tokens outside 1..{host.MAX_CALL_TOKENS}",
    )


def _key(w13, top_k: int):
    """(hidden, intermediate, top_k) of gate-only w1 ``[experts, I, H / 2]`` (packed FP4)."""
    return (2 * w13.shape[-1], w13.shape[-2], top_k)


def relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False,
                              w2_rows: bool = False):  # fmt: skip
    """One layer's local experts in the kernel layouts; once, before graph capture. From the row-major checkpoint
    layouts (w1 [experts, I, H / 2], w2 [experts, H, I / 2] packed FP4 with e8m0 scales), or with ``shuffled`` the
    tensors as they are (no copy): AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` bytes with
    ``gate_up=False``. ``w2_rows``: w2's codes in the row layout whose decode GEMM2 skips the rows ReLU² zeroes (with
    ``shuffled``, already re-laid by ``prepare_relu2_norm_expert_weights``)."""
    pkg = _ROUTES.package(_key(w13, top_k))
    make = pkg.ExpertWeights.from_shuffled if shuffled else pkg.ExpertWeights.from_row_major
    return make(w13, w13_scale, w2, w2_scale, w2_rows)


def prepare_relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False,
                                      tokens: int = 1, w2_rows: bool = False):  # fmt: skip
    """``relu2_norm_expert_weights``, or the reason no package serves these experts for up to ``tokens`` rows.
    ``shuffled`` and ``w2_rows``: re-lay ``w2`` into the row layout in place (no second copy; the tensor then serves
    this op and ``relu2_norm_expert_parallel``, whose weights take ``w2_rows`` too)."""
    hidden, inter, top_k = _key(w13, top_k)

    def make():
        if shuffled and w2_rows:
            _ROUTES.package((hidden, inter, top_k)).w2_shuffled_to_rows_(w2)
        return relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k, shuffled=shuffled, w2_rows=w2_rows)

    return prepare(_static(hidden, inter, top_k, w13.shape[0], tokens), make)


def relu2_norm_experts_blocker(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, *, out=None,
                               expert_offset: int = 0, **kwargs) -> str | None:  # fmt: skip
    """None when a package serves this call (``w`` from ``relu2_norm_expert_weights``), else why not."""
    key = _ROUTES.owner(type(w))
    if key is None:
        return f"{_OP}: weights {type(w).__name__} not built by relu2_norm_expert_weights"
    if x.ndim != 2 or x.shape[1] != key[0] or not x.is_contiguous():
        return f"{_OP}: x must be contiguous [rows, {key[0]}]"
    n = x.shape[0]
    host = _ROUTES.package(key).host
    if x_scales is None:
        x_reason = None if x.dtype == torch.bfloat16 else f"{_OP}: x without scales must be bf16"
    else:
        scale_dtypes = (torch.uint8,) + ((torch.float8_e8m0fnu,) if hasattr(torch, "float8_e8m0fnu") else ())
        x_reason = first(
            None if x.dtype in (torch.float8_e4m3fn, torch.uint8) else f"{_OP}: x with scales must be e4m3 or uint8",
            None if (x_scales.ndim == 2 and tuple(x_scales.shape) == (n, key[0] // 32)
                     and x_scales.dtype in scale_dtypes and x_scales.is_contiguous())
            else f"{_OP}: x_scales must be contiguous e8m0 [rows, {key[0] // 32}]",
        )
    ring_tables = kwargs.get("ring_tables")
    if ring_tables is None:
        ring_reason = None
    else:
        ring_layer = kwargs.get("ring_layer", 0)
        ring_reason = first(
            None if w.n_experts >= host.RING_BLOCK
            else f"{_OP}: ring_tables requires >= {host.RING_BLOCK} local experts",
            None if (isinstance(ring_tables, torch.Tensor) and ring_tables.dtype == torch.int32
                     and ring_tables.is_contiguous() and ring_tables.numel() >= host.T_WORDS)
            else f"{_OP}: ring_tables must be contiguous int32 with >= {host.T_WORDS} elements",
            None if 0 <= ring_layer < host.RING_LAYERS
            else f"{_OP}: ring_layer {ring_layer} outside 0..{host.RING_LAYERS - 1}",
            None if 0 <= expert_offset < host.RING_E and expert_offset % host.RING_BLOCK == 0
            else f"{_OP}: ring expert_offset {expert_offset} must be a multiple of {host.RING_BLOCK} "
            f"in 0..{host.RING_E - 1}",
        )
    return first(
        _static(*key, w.n_experts, n),
        x_reason,
        ring_reason,
        None if not (kwargs.get("return_slots", False) and n > host.MAX_TOKENS)
        else f"{_OP}: return_slots requires rows <= {host.MAX_TOKENS}",
        None if not (kwargs.get("return_slots", False) and w.w2_rows) else f"{_OP}: return_slots reads w2 shuffled",
        None if tuple(topk_ids.shape) == (n, key[2]) else f"{_OP}: topk_ids must be [rows, {key[2]}]",
        None if tuple(topk_weights.shape) == (n, key[2]) and topk_weights.dtype == torch.float32
        else f"{_OP}: topk_weights must be fp32 [rows, {key[2]}]",
        None if (norm_scale.dtype == torch.float32 and norm_scale.is_contiguous()
                 and tuple(norm_scale.shape) == (w.n_experts, key[0])) else
        f"{_OP}: norm_scale must be contiguous fp32 [{w.n_experts}, {key[0]}]",
        None if out is None or (out.dtype == torch.bfloat16 and out.is_contiguous() and tuple(out.shape) == (n, key[0]))
        else f"{_OP}: out must be contiguous bf16 [rows, {key[0]}]",
    )


def relu2_norm_experts(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs):
    """The route-weighted sum of each row's experts, every expert's output RMS-normalized with its ``norm_scale`` row
    first; ``w`` from ``relu2_norm_expert_weights`` (it names the package); as the shape package's
    ``mxfp4_experts`` (``out``, ``expert_offset``)."""
    key = _ROUTES.owner(type(w))
    if key is None:
        raise ValueError(f"{_OP}: weights {type(w).__name__} not built by relu2_norm_expert_weights")
    return _ROUTES.package(key).mxfp4_experts(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs)


def relu2_norm_expert_parallel_shapes() -> frozenset:
    """(world, hidden, per-expert intermediate, top_k) keys."""
    return _FUSED_EP.shapes()


def relu2_norm_expert_parallel_blocker(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                       experts_per_rank: int = 32, max_tokens: int = 1024) -> str | None:  # fmt: skip
    """None when the fused EP MoE serves this layer on one node for up to ``max_tokens`` rows per rank. A collective:
    decide it the same on every rank (from the global maximum of tokens per rank)."""
    key = (world, hidden, inter, top_k)
    reason = _FUSED_EP.blocker(key)
    if reason is not None:
        return reason
    host = _FUSED_EP.package(key).host
    return first(
        None if 1 <= experts_per_rank <= host.NE_MAX else f"{_EP_OP}: {experts_per_rank} experts per rank outside "
        f"1..{host.NE_MAX}",
        None if max_tokens <= host.MAX_TOKENS else f"{_EP_OP}: {max_tokens} tokens per rank above {host.MAX_TOKENS}",
    )


def relu2_norm_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                               experts_per_rank: int = 32, max_tokens: int = 1024, push: bool = True):  # fmt: skip
    """One rank's fused EP MoE (IPC pool, control words, scratch): a collective, created on every rank before graph
    capture, one per process for every layer. ``ep(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out=None,
    rows_hint=None, fp8_return=False, shared_up=None)`` runs a layer (``w`` from ``relu2_norm_expert_weights``);
    ``ep.warm_up(w)`` compiles every token tier (a collective). ``shared_up`` from ``ep.shared_up_weights``: the call
    also computes the shared expert's up projection, where ``ep.serves_shared_up(rows)``. ``push`` False, the same on
    every rank, where no call returns enough bf16 rows to push them from movers (decode only, MXFP8 returns): an 8-rank
    pool then holds no staging rows (256 MiB)."""
    key = (world, hidden, inter, top_k)
    return _FUSED_EP.package(key).ExpertParallel(rank, world, group, device, epr=experts_per_rank, push=push)


def prepare_relu2_norm_expert_parallel(rank: int, world: int, group, device, *, hidden: int, inter: int, top_k: int,
                                       experts_per_rank: int = 32, max_tokens: int = 1024,
                                       push: bool = True):  # fmt: skip
    """``relu2_norm_expert_parallel``'s object, or the reason the fused EP MoE does not serve this layer."""
    kw = dict(hidden=hidden, inter=inter, top_k=top_k, experts_per_rank=experts_per_rank, max_tokens=max_tokens)
    return prepare(relu2_norm_expert_parallel_blocker(rank, world, group, device, **kw),
                   lambda: relu2_norm_expert_parallel(rank, world, group, device, push=push, **kw))
