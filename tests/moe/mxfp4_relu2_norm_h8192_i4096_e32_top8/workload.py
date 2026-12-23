# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared test and benchmark inputs: MXFP4 experts, norm scales, MXFP8 activations and routing of the served shape."""

import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import host, mxfp4_experts
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.reference import E, H, I, TOPK, quantize_mxfp8

# TP8 + EP8: every rank sees all tokens and owns 32 of 256 experts, so ~1 of 8 routes is local
TOKENS = (1, 7, 16, 64, 72, 128, 192, 288, 448, 1024)
EPS = 1e-12


def require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip(f"gfx950 only, found {arch}")


def make_experts(seed: int = 0, e: int = E):
    """Random MXFP4 experts, scales over 6 binades: (w1 codes ``[e, 4096, 4096]``, w1 e8m0 ``[e, 4096, 256]``,
    w2 codes ``[e, 8192, 2048]``, w2 e8m0 ``[e, 8192, 128]``), row-major, uint8."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g)

    return (rnd(0, 256, (e, I, H // 2)), rnd(115, 121, (e, I, H // 32)),
            rnd(0, 256, (e, H, I // 2)), rnd(115, 121, (e, H, I // 32)))


def make_norm_scale(seed: int = 0, e: int = E):
    g = torch.Generator(device="cuda").manual_seed(seed + 5)
    return torch.rand((e, H), device="cuda", generator=g) * 2 + 0.1


def make_activation(n: int, seed: int = 0, scale: float = 1.0):
    """MXFP8 activations: (e4m3 codes ``[n, 8192]``, e8m0 ``[n, 256]``)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    return quantize_mxfp8((torch.randn((n, H), device="cuda", generator=g) * scale).bfloat16())


def make_routes(n: int, dist: str = "uniform", seed: int = 0, e: int = E, global_e: int = 256):
    """(topk_ids i32 ``[n, 8]``, topk_weights f32 ``[n, 8]``) as one EP rank sees them: 8 distinct of ``global_e``
    experts per token, the local ones (``[0, e)``) kept and the rest -1. ``uniform``: equal odds; ``skew``: odds
    ~ 1 / (rank + 1) over a per-seed random expert order; ``local``: every route local."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = e if dist == "local" else global_e
    logits = torch.zeros(pool, device="cuda")
    if dist == "skew":
        order = torch.randperm(pool, device="cuda", generator=g)
        logits[order] = -torch.log(torch.arange(1, pool + 1, device="cuda").float())
    gumbel = -torch.log(-torch.log(torch.rand((n, pool), device="cuda", generator=g).clamp_min(1e-20)))
    ids = (logits + gumbel).topk(TOPK, dim=1).indices.int()
    ids = torch.where(ids < e, ids, torch.full_like(ids, -1))
    return ids, torch.rand((n, TOPK), device="cuda", generator=g) * 2


def slots_sum(xc, xs, w, ids, wt, ns):
    """The separate launches' sum. A call of fewer than 257 tokens gets unrouted ones on top: the tiers below split
    GEMM1 over K waves, which rounds differently before ReLU² than the sorted launch."""
    n, pad = ids.shape[0], (0, 0, 0, max(0, 257 - ids.shape[0]))
    fill = torch.nn.functional.pad
    xc, xs, ids, wt = fill(xc.view(torch.uint8), pad), fill(xs, pad), fill(ids, pad, value=-1), fill(wt, pad)
    slots = mxfp4_experts(xc.contiguous(), xs.contiguous(), w, wt, ids, ns, EPS, return_slots=True)
    return host.combine_slots(slots, ids, wt, ns, EPS)[:n]
