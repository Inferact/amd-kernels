# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared expert H6144 I2048: MXFP8 gate/up, standard SwiGLU + MXFP8 quant, MXFP8 down.

The gate/up shape (N 4096 x K 6144) has no tuned shape folder yet, and the down shape uses
explicit configurations so every served M maps to one of a small fixed set of kernels
(measured tuning of both shapes is the next step)."""

from dataclasses import dataclass

import torch

H, I = 6144, 2048  # noqa: E741


def _mxfp8_config(m: int):
    from amd_kernels.gemm.mxfp8_common.gemm import _Config

    if m <= 128:
        return _Config(32, 64, 128, 0, 0, 4)
    if m <= 640:
        return _Config(64, 64, 128, 0, 0, 1)
    if m <= 1024:
        return _Config(128, 128, 128, 2, 4, 1)
    return _Config(128, 256, 128, 2, 4, 1)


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

        assert tuple(w13.shape) == (2 * I, H) and tuple(w2.shape) == (H, I), (w13.shape, w2.shape)
        assert tuple(s13.shape) == (2 * I, H // 32) and tuple(s2.shape) == (H, I // 32)
        w13_c = w13.view(torch.float8_e4m3fn).contiguous()
        s13_c = s13.view(torch.uint8).contiguous()
        w2_c = w2.view(torch.float8_e4m3fn).contiguous()
        s2_c = s2.view(torch.uint8).contiguous()
        w13_sh, s13_sh = gemm.preshuffle_mxfp8_weight(w13_c, s13_c)
        w2_sh, s2_sh = gemm.preshuffle_mxfp8_weight(w2_c, s2_c)
        return cls(w13_sh, s13_sh, w2_sh, s2_sh)

    def tp_operands(self):
        return self.w13, self.s13, self.w2, self.s2


def shared_expert_forward(x: torch.Tensor, sw: SharedWeights) -> torch.Tensor:
    """``down(SwiGLU(gate_up(x)))`` bf16 [M, H]."""
    from amd_kernels.gemm.mxfp8_common import gemm
    from .shared_act import swiglu_mxfp8

    cfg = _mxfp8_config(x.shape[0])
    xq, xs = gemm.mxfp8_e4m3_quantize_aiter(x)
    gu = gemm.mxfp8_gemm(xq, xs, sw.w13, sw.s13, torch.bfloat16, activation_scale_preshuffled=True, config=cfg)
    hq, hs = swiglu_mxfp8(gu)
    return gemm.mxfp8_gemm(hq, hs, sw.w2, sw.s2, torch.bfloat16, activation_scale_preshuffled=True, config=cfg)
