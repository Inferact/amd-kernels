# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gate-only ReLU² MXFP4 routed experts with each expert's output RMSNorm before the top-k sum (Amazon Ergo): one
rank's experts, routed by (hidden, per-rank intermediate, top_k) (``_ROUTES``)."""

import torch

from amd_kernels.routes import Routes, first, prepare

_ROUTES = Routes(
    "relu2_norm_experts",
    {(8192, 4096, 8): "amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8"},
    ("hidden", "inter", "top_k"),
)
_OP = _ROUTES.op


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


def relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False):
    """One layer's local experts in the kernel layouts; once, before graph capture. From the row-major checkpoint
    layouts (w1 [experts, I, H / 2], w2 [experts, H, I / 2] packed FP4 with e8m0 scales), or with ``shuffled`` the
    tensors as they are (no copy): AITER's ``shuffle_weight_a16w4`` / ``shuffle_scale_a16w4`` bytes with
    ``gate_up=False``."""
    pkg = _ROUTES.package(_key(w13, top_k))
    make = pkg.ExpertWeights.from_shuffled if shuffled else pkg.ExpertWeights.from_row_major
    return make(w13, w13_scale, w2, w2_scale)


def prepare_relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k: int, *, shuffled: bool = False,
                                      tokens: int = 1):  # fmt: skip
    """``relu2_norm_expert_weights``, or the reason no package serves these experts for up to ``tokens`` rows."""
    hidden, inter, top_k = _key(w13, top_k)
    return prepare(_static(hidden, inter, top_k, w13.shape[0], tokens),
                   lambda: relu2_norm_expert_weights(w13, w13_scale, w2, w2_scale, top_k, shuffled=shuffled))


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
    return first(
        _static(*key, w.n_experts, n),
        x_reason,
        None if not (kwargs.get("return_slots", False) and n > host.MAX_TOKENS)
        else f"{_OP}: return_slots requires rows <= {host.MAX_TOKENS}",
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
