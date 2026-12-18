# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference of the fused expert-parallel MoE: the contract the tests check (never called in serving).

Operands as ``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``: activations MXFP8 (e4m3 ``[M, 8192]`` + e8m0 ``[M, 256]``),
weights MXFP4 per rank in checkpoint layouts ``w1 [epr, 4096, 4096]`` (gate-only), ``w1_scale [epr, 4096, 256]``,
``w2 [epr, 8192, 2048]``, ``w2_scale [epr, 8192, 128]``; ``norm_scale [epr * world, 8192]`` fp32, the output norm scale
of every physical expert. Global expert id ``e`` lives on rank ``e // epr`` as its expert ``e % epr``.

Numerics, per (token, slot) route of expert e: ``g = x @ w1[e].T`` in fp32; ``act = relu(g)^2`` in fp32, quantized to
MXFP8 per 32 columns (e8m0 = the exponent of ``ceil_pow2(amax * fp32(1 / 448))``, at least 1);
``y = bf16(q @ w2[e].T)``; the slot is ``bf16(y * rsqrt(mean(y^2) + eps) * norm_scale[e])``.
``out[t] = bf16(sum over the 8 slots in slot order of w_route * slot, fp32)``. The kernels sum each row's squares per
GEMM2 column tile and accumulate in another order, so the tests bound the cosine (>= 0.99999, each row >= 0.9999).
"""

import torch

H, I, E, TOPK = 8192, 4096, 32, 8
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Row-major MXFP4 (``[.., K/2]`` u8, ``[.., K/32]`` e8m0 u8) -> f32 ``[.., K]``."""
    lut = torch.cat([_GRID, -_GRID]).to(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], dim=-1).flatten(-2)
    return v * torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)


def dequant_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 ``[M, K]`` + e8m0 ``[M, K/32]`` -> f32 ``[M, K]``."""
    m, k = codes.shape
    v = codes.float().reshape(m, k // 32, 32)
    return (v * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).reshape(m, k)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 / bf16 ``[M, K]`` -> e4m3 codes ``[M, K]``, e8m0 bytes ``[M, K/32]``."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, k)
    return codes.to(torch.float8_e4m3fn), e.to(torch.uint8)


def ep_reference(x_codes, x_scales, weights, topk_weights, topk_ids, norm_scale, eps, fp8_return=False) -> torch.Tensor:
    """bf16 ``[M, 8192]`` of a source rank's ``M`` tokens: ``weights`` holds one ``(w1, w1_scale, w2, w2_scale)``
    tuple of checkpoint-layout tensors per rank (equal expert counts), ``topk_ids`` are global expert ids (an id
    outside [0, epr * len(weights)) is not routed and contributes zero). ``fp8_return``: ``y`` is rounded to MXFP8
    (``quantize_mxfp8``) before the norm, as the rows travel back."""
    m = x_codes.shape[0]
    epr = weights[0][0].shape[0]
    x = dequant_mxfp8(x_codes, x_scales)
    normed = torch.zeros((m, TOPK, H), dtype=torch.bfloat16, device=x.device)
    for e in topk_ids.unique().tolist():
        if not 0 <= e < epr * len(weights):
            continue
        w1, w1s, w2, w2s = weights[e // epr]
        le = e % epr
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        g = x[t] @ dequant_mxfp4(w1[le], w1s[le]).t()
        q = dequant_mxfp8(*quantize_mxfp8(torch.relu(g).square()))
        y = (q @ dequant_mxfp4(w2[le], w2s[le]).t()).bfloat16().float()
        if fp8_return:
            y = dequant_mxfp8(*quantize_mxfp8(y))
        normed[t, s] = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * norm_scale[e].float()).bfloat16()
    routed = ((topk_ids >= 0) & (topk_ids < epr * len(weights))).float()
    acc = normed[:, 0].float() * (topk_weights[:, 0].float() * routed[:, 0]).unsqueeze(1)
    for s in range(1, TOPK):
        acc = acc + normed[:, s].float() * (topk_weights[:, s].float() * routed[:, s]).unsqueeze(1)
    return acc.bfloat16()
