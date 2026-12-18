# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared test inputs of the fused expert-parallel MoE: per-rank MXFP4 experts, norm scales, MXFP8 / bf16 tokens,
global routes."""

import torch
from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.reference import H, I, TOPK, quantize_mxfp8

EPS = 1e-12


def make_experts(seed: int, device, epr: int = 32):
    """One rank's random MXFP4 experts, row-major, uint8: (w1 ``[epr, 4096, 4096]``, w1 e8m0 ``[epr, 4096, 256]``,
    w2 ``[epr, 8192, 2048]``, w2 e8m0 ``[epr, 8192, 128]``)."""
    g = torch.Generator(device=device).manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=device, generator=g)

    # output magnitudes differ by up to 16x over the experts: the per-expert norm is what makes them comparable
    spread = (torch.arange(epr, device=device, dtype=torch.uint8) % 5).view(epr, 1, 1)
    return (rnd(0, 256, (epr, I, H // 2)), rnd(115, 121, (epr, I, H // 32)), rnd(0, 256, (epr, H, I // 2)),
            rnd(113, 119, (epr, H, I // 32)) + spread)


def make_norm_scale(n_experts: int, device):
    """Every physical expert's output norm scale ``[n_experts, 8192]`` f32 (the same on every rank)."""
    g = torch.Generator(device=device).manual_seed(4242)
    return torch.rand((n_experts, H), device=device, generator=g) * 2 + 0.1


def make_routes(n: int, world: int, kind: str, seed: int, device, epr: int = 32):
    """(ids i32 ``[n, 8]`` global expert ids, weights f32 ``[n, 8]``): 8 distinct experts per token. ``uniform``:
    equal odds; ``skew``: odds ~ 1 / (rank + 1) over a fixed random order; ``hot``: every route on rank 0."""
    g = torch.Generator(device=device).manual_seed(seed)
    ne = epr * world
    logits = torch.zeros(ne, device=device)
    if kind == "skew":
        order = torch.randperm(ne, device=device, generator=torch.Generator(device=device).manual_seed(99))
        logits[order] = -torch.log(torch.arange(1, ne + 1, device=device).float())
    elif kind == "hot":
        logits[epr:] = -1e4
    gumbel = -torch.log(-torch.log(torch.rand((n, ne), device=device, generator=g).clamp_min(1e-20)))
    ids = (logits + gumbel).topk(TOPK, dim=1).indices.int()
    return ids, torch.rand((n, TOPK), device=device, generator=g) * 2


def make_tokens(n: int, seed: int, device):
    """bf16 rows and their MXFP8 form (e4m3 codes, e8m0 ``[n, 256]``)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, H), device=device, generator=g).bfloat16()
    codes, scales = quantize_mxfp8(x)
    return x, codes, scales
