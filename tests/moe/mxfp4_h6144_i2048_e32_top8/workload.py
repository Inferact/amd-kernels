# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared test and benchmark inputs for the H6144 I2048 E32 top8 MoE entry."""

import pytest
import torch

from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8 import MoeWeights, SharedWeights

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741
ROUTED_SCALING = 2.5
SERVED_TOKENS = (1, 8, 16, 32, 64, 128, 256, 512, 640, 641, 1024, 2048, 4096, 8192)


def require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950":
        pytest.skip(f"gfx950 only, found {arch}")


def make_experts(num_experts: int = E, seed: int = 0):
    """Random MXFP4 routed experts in checkpoint layout: (w13, s13, w2, s2)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g)

    return (rnd(0, 256, (num_experts, 2 * I, H // 2)), rnd(118, 124, (num_experts, 2 * I, H // 32)),
            rnd(0, 256, (num_experts, H, I // 2)), rnd(118, 124, (num_experts, H, I // 32)))


def make_shared(seed: int = 607):
    """Random MXFP8 shared expert: (raw row-major tensors, SharedWeights)."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def weight(n, k):
        q = (torch.randn((n, k), device="cuda", generator=g) * 20).to(torch.float8_e4m3fn).view(torch.uint8)
        s = torch.randint(118, 124, (n, k // 32), device="cuda", dtype=torch.uint8, generator=g)
        return q, s

    raw = (*weight(2 * I, H), *weight(H, I))
    return raw, SharedWeights.from_row_major(*raw)


def make_weights(seed: int = 0):
    """(raw routed/scaled tuple, MoeWeights with the router and shared expert)."""
    raw = make_experts(seed=seed)
    sraw, shared = make_shared()
    g = torch.Generator(device="cuda").manual_seed(seed + 100)
    gate = (torch.randn((E, H), device="cuda", generator=g) / H**0.5).float()
    bias = (torch.randn((E,), device="cuda", generator=g) * 0.01).float()
    w = MoeWeights.from_row_major(gate, bias, *raw, shared=shared, routed_scaling_factor=ROUTED_SCALING)
    return (raw, sraw, gate, bias), w


def make_activation(tokens: int, seed: int = 13, scale: float = 0.5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((tokens, H), device="cuda", generator=g) * scale).bfloat16()


def make_routing(tokens: int, seed: int = 11, skewed: bool = False):
    """(fp32 weights [M, TOPK] with routed scale, int32 ids [M, TOPK]) with distinct experts per token."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if skewed:
        p = torch.arange(1, E + 1, device="cuda", dtype=torch.float32) ** -1.2
        ids = torch.multinomial(p.expand(tokens, E), TOPK, generator=g)
    else:
        ids = torch.rand((tokens, E), device="cuda", generator=g).topk(TOPK).indices
    w = torch.rand((tokens, TOPK), device="cuda", generator=g) + 0.5
    w = w / w.sum(1, keepdim=True) * ROUTED_SCALING
    return w.contiguous(), ids.int().contiguous()


def replay_check(fn):
    """(eager outputs, CUDA graph replay outputs) of a zero-argument callable returning tensors."""
    fn()
    torch.cuda.synchronize()
    eager = [t.clone() for t in fn()]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = fn()
    graph.replay()
    torch.cuda.synchronize()
    return eager, [t.clone() for t in replayed]
