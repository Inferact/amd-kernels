# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared test inputs of the fused expert-parallel MXFP8 MoE: per-rank MXFP8 experts, an MXFP8 shared expert, MXFP8 /
bf16 tokens, global routes."""

import torch
from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8.reference import H, I, TOPK, quantize_mxfp8


def _codes(g, shape, device):
    """Random e4m3 codes without NaN (as uint8)."""
    c = torch.randint(0, 255, shape, dtype=torch.uint8, device=device, generator=g)
    return torch.where((c & 0x7F) == 0x7F, c ^ 1, c)


def make_experts(seed: int, device, epr: int = 32):
    """One rank's random MXFP8 experts, row-major, uint8: (w13 ``[epr, 4096, 6144]``, w13 e8m0 ``[epr, 4096, 192]``,
    w2 ``[epr, 6144, 2048]``, w2 e8m0 ``[epr, 6144, 64]``)."""
    g = torch.Generator(device=device).manual_seed(seed)

    def scales(shape):
        return torch.randint(110, 116, shape, dtype=torch.uint8, device=device, generator=g)

    return (_codes(g, (epr, 2 * I, H), device), scales((epr, 2 * I, H // 32)), _codes(g, (epr, H, I), device),
            scales((epr, H, I // 32)))


def make_shared(seed: int, device):
    """A random MXFP8 shared expert as the checkpoint holds it: e4m3 ``w13 [4096, 6144]`` (gate rows, then up rows),
    ``w2 [6144, 2048]`` and e8m0 scales per 1x32 (``[4096, 192]``, ``[6144, 64]``)."""
    w13, s13, w2, s2 = make_experts(seed, device, 1)
    return w13[0], s13[0], w2[0], s2[0]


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
    return ids, 2.5 * torch.softmax(torch.randn((n, TOPK), device=device, generator=g), -1)


def make_tokens(n: int, seed: int, device):
    """bf16 rows and their MXFP8 form (e4m3 codes, e8m0 ``[n, 192]``)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, H), device=device, generator=g).bfloat16()
    codes, scales = quantize_mxfp8(x)
    return x, codes, scales
