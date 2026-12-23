# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared test and benchmark inputs for the H6144 I2048 E32 top8 MXFP8 MoE entry."""

import pytest
import torch

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import MoeWeights, SharedWeights
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reference import mxfp8_quant_ref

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
    """Random MXFP8 routed experts in row-major layout: (w13, s13, w2, s2), quantized from normal f32."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13q, w13s = mxfp8_quant_ref(torch.randn((num_experts, 2 * I, H), device="cuda", generator=g) * 0.05)
    w2q, w2s = mxfp8_quant_ref(torch.randn((num_experts, H, I), device="cuda", generator=g) * 0.05)
    return w13q.view(torch.float8_e4m3fn), w13s, w2q.view(torch.float8_e4m3fn), w2s


def make_shared(seed: int = 607):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13q, w13s = mxfp8_quant_ref(torch.randn((2 * I, H), device="cuda", generator=g) * 0.05)
    w2q, w2s = mxfp8_quant_ref(torch.randn((H, I), device="cuda", generator=g) * 0.05)
    raw = (w13q.view(torch.float8_e4m3fn), w13s, w2q.view(torch.float8_e4m3fn), w2s)
    return raw, SharedWeights.from_row_major(*raw)


def make_weights(seed: int = 0):
    raw = make_experts(seed=seed)
    sraw, shared = make_shared()
    g = torch.Generator(device="cuda").manual_seed(seed + 100)
    gate = (torch.randn((E, H), device="cuda", generator=g) / H**0.5).float()
    bias = (torch.randn((E,), device="cuda", generator=g) * 0.01).float()
    raw_u = (raw[0].view(torch.uint8), raw[1], raw[2].view(torch.uint8), raw[3])
    w = MoeWeights.from_row_major(gate, bias, *raw_u, shared=shared, routed_scaling_factor=ROUTED_SCALING)
    return (raw_u, sraw, gate, bias), w


def make_activation(tokens: int, seed: int = 13, scale: float = 0.5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((tokens, H), device="cuda", generator=g) * scale).bfloat16()


def make_routing(tokens: int, seed: int = 11, skewed: bool = False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if skewed:
        p = torch.arange(1, E + 1, device="cuda", dtype=torch.float32) ** -1.2
        ids = torch.multinomial(p.expand(tokens, E), TOPK, generator=g)
    else:
        ids = torch.rand((tokens, E), device="cuda", generator=g).topk(TOPK).indices
    w = torch.rand((tokens, TOPK), device="cuda", generator=g) + 0.5
    w = w / w.sum(1, keepdim=True) * ROUTED_SCALING
    return w.float().contiguous(), ids.int().contiguous()


def replay_check(fn):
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
