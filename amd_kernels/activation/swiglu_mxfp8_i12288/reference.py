# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The torch contract of ``swiglu_mxfp8``.

``swiglu_standard``: standard SwiGLU of a split-layout gate_up row (gate | up): ``silu(gate) * up`` in fp32,
one bf16 rounding. ``quantize_mxfp8``: the Triton MXFP8 quantizer of that bf16 value (1 x 32 blocks, E8M0 scale
``clamp(ceil(log2(amax / 448)) + 127, 0, 254)``, e4m3 codes of ``act * 2^(127 - scale)``), in the layout the down
GEMM reads (row-major or (16, 16) tiles; scales in AITER's shuffled layout).

Tolerance: the kernel's codes and scales equal this reference bit for bit on finite inputs.
"""

import torch


def swiglu_standard(gate_up: torch.Tensor) -> torch.Tensor:
    """Standard SwiGLU: ``silu(gate) * up`` in fp32, one bf16 rounding."""
    d = gate_up.shape[-1] // 2
    g = gate_up[..., :d].float()
    u = gate_up[..., d:].float()
    return (g * torch.sigmoid(g) * u).bfloat16()


def quantize_mxfp8(act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-major e4m3 codes [m, K] and e8m0 scale bytes [m, K / 32] of a bf16 [m, K]."""
    m, k = act.shape
    x = act.float().view(m, k // 32, 32)
    amax = x.abs().amax(-1).clamp_min(torch.finfo(torch.float32).tiny)
    sb = torch.clamp(torch.ceil(torch.log2(amax / 448.0)) + 127.0, 0.0, 254.0)
    q = (x * torch.exp2(127.0 - sb)[..., None]).view(m, k).to(torch.float8_e4m3fn)
    return q, sb.to(torch.uint8)


def shuffle_scales(sb: torch.Tensor) -> torch.Tensor:
    """e8m0 bytes [m, K / 32] -> AITER's shuffled layout [ceil(m / 32) * 32, K / 32]."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    m, g = sb.shape
    rows = (m + 31) // 32 * 32
    pad = torch.zeros((rows, g), dtype=torch.uint8, device=sb.device)
    pad[:m] = sb
    return shuffle_scale_a16w4(pad, 1, False).reshape(rows, g)
