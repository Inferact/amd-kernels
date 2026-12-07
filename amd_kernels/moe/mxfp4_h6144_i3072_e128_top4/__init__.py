# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP4 routed MoE H6144 I3072 E128 top-4 with an MXFP8 shared expert (TP1 prefill)."""

import torch

from .chain import MoeWeights, mxfp4_moe, warm_up_mxfp4_moe
from .prefill import mxfp4_moe_prefill
from .shared_expert import SharedWeights, set_dbo_query

__all__ = [
    "MoeWeights",
    "SharedWeights",
    "mxfp4_moe",
    "warm_up_mxfp4_moe",
    "set_dbo_query",
    "unsupported_reason",
    "mxfp4_moe_prefill",
]

H, I, E, TOPK = 6144, 3072, 128, 4  # noqa: E741
SWIGLU_OAI = (1.702, 7.0, 1.0)


def unsupported_reason(
    w13, w13_scale, w2, w2_scale, shared_w13, shared_s13, shared_w2, shared_s2, swiglu=SWIGLU_OAI
) -> str | None:
    """None when ``MoeWeights.from_row_major`` (with ``SharedWeights``) takes these checkpoint-layout tensors."""
    if any(abs(a - b) > 1e-6 for a, b in zip(swiglu, SWIGLU_OAI)):
        return f"needs SwiGLU-OAI (alpha, limit, beta) {SWIGLU_OAI}, got {tuple(swiglu)}"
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
