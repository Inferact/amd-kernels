# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared H6144 I3072 expert: MXFP8 gate/up (6144 x 6144) + SwiGLU-OAI + MXFP8 down (6144 x 3072)."""

from dataclasses import dataclass

import torch

H, I = 6144, 3072  # noqa: E741
SWIGLU_ALPHA = 1.702
SWIGLU_BETA = 1.0
SWIGLU_LIMIT = 7.0


def set_dbo_query(query) -> None:
    """No-op compatibility hook for ``mxfp4_moe_common.mxfp4_moe_set_dbo_query`` (TP1 shared expert runs on the caller's stream)."""
    del query


@dataclass
class SharedWeights:
    """Shared expert MXFP8 weights and scales preshuffled for ``gemm.mxfp8_common``."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor

    @classmethod
    def from_row_major(cls, w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor):
        from amd_kernels.gemm.mxfp8_common import gemm

        assert w13.shape == (2 * I, H) and w2.shape == (H, I), (w13.shape, w2.shape)
        assert s13.shape == (2 * I, H // 32) and s2.shape == (H, I // 32), (s13.shape, s2.shape)
        w13_c = w13.view(torch.float8_e4m3fn).clone()
        s13_c = s13.view(torch.uint8).clone()
        w2_c = w2.view(torch.float8_e4m3fn).clone()
        s2_c = s2.view(torch.uint8).clone()
        gemm.preshuffle_mxfp8_weight_(w13_c, s13_c)
        gemm.preshuffle_mxfp8_weight_(w2_c, s2_c)
        return cls(w13_c, s13_c, w2_c, s2_c)


def shared_expert_forward(x: torch.Tensor, sw: SharedWeights) -> torch.Tensor:
    """``down(SwiGLU-OAI(gate_up(x)))``, bf16 ``[M, H]``."""
    from amd_kernels.activation.swiglu_oai_mxfp8_i3072 import swiglu_oai_mxfp8
    from amd_kernels.gemm.mxfp8_common import gemm

    gu = gemm.mxfp8_linear(x, sw.w13, sw.s13, torch.bfloat16)
    hq, hs = swiglu_oai_mxfp8(gu, alpha=SWIGLU_ALPHA, beta=SWIGLU_BETA, limit=SWIGLU_LIMIT, form="fp32")
    return gemm.mxfp8_gemm(hq, hs, sw.w2, sw.s2, torch.bfloat16, activation_scale_preshuffled=True)
