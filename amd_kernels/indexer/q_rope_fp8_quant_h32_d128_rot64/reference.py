# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch contract of the indexer query RoPE + e4m3 quant and scaled head weights.

Interleaved (GPT-J) RoPE on the 64 dims starting at ``rot_start`` (0 for leading-half RoPE, 64 for the
trailing-half layout) of each 128-dim head: pair ``(2j, 2j + 1)`` rotates by ``cos_sin_cache[position]`` (columns
0..31 cos, 32..63 sin), in fp32 from the bf16 query, with no bf16 rounding between RoPE and quant. Per head, the
e4m3 (e4m3fn, saturated to +-448, RNE) codes are ``clamp(x / scale, -448, 448)`` where
``scale = exp2(ceil(log2(max(amax, 1e-4) / 448)))`` (ue8m0, the exponent taken from the float bits:
``((bits(max(amax, 1e-4) / 448) + 0x7FFFFF) & 0x7F800000)``); ``amax = max(|x|)`` over the 128 dims.
``weights_out = (fp32(w) * scale) * weights_scale`` in fp32.
"""

import torch

HEADS = 32
DIM = 128
ROT = 64
FP8_MAX = 448.0
FLOOR = 1e-4


def q_rope_fp8_quant_ref(
    q: torch.Tensor,  # [n, 32, 128] bf16
    positions: torch.Tensor,  # [n] int64
    cos_sin_cache: torch.Tensor,  # [rows, 64] fp32 or bf16
    weights: torch.Tensor,  # [n, 32] bf16 or fp32
    weights_scale: float,
    rot_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (q_fp8 torch.float8_e4m3fn ``[n, 32, 128]``, weights_out fp32 ``[n, 32]``)."""
    assert rot_start in (0, 64)
    x = q.float()
    cs = cos_sin_cache[positions].float()
    half = ROT // 2
    cos = cs[:, :half][:, None, :]
    sin = cs[:, half:ROT][:, None, :]
    out = x.clone()
    even = x[..., rot_start : rot_start + ROT : 2]
    odd = x[..., rot_start + 1 : rot_start + ROT : 2]
    out[..., rot_start : rot_start + ROT : 2] = even * cos - odd * sin
    out[..., rot_start + 1 : rot_start + ROT : 2] = odd * cos + even * sin
    amax = out.abs().amax(-1, keepdim=True)
    ratio = torch.maximum(amax, torch.tensor(FLOOR, dtype=torch.float32, device=q.device)) / FP8_MAX
    exp_bits = (ratio.view(torch.int32) + 0x7FFFFF) & 0x7F800000
    scale = exp_bits.view(torch.float32)
    q_fp8 = (out / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w = weights.float() * scale.squeeze(-1)
    weights_out = w * torch.tensor(weights_scale, dtype=torch.float32, device=q.device)
    return q_fp8, weights_out
