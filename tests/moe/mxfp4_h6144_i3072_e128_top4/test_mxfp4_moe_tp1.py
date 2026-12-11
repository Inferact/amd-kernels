# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""End-to-end tests for TP1 MXFP4 MoE (H 6144, I 3072, E 128, top-4) via the unified moe op entry."""

import pytest
import torch

from amd_kernels.moe import mxfp4_moe, mxfp4_moe_shapes, prepare_mxfp4_moe_weights
from amd_kernels.moe.mxfp4_h6144_i3072_e128_top4.reference import E, H, I, TOPK, moe_reference, sum_partials
from amd_kernels.gemm.mxfp8_common.reference import dequantize_mxfp8 as dequant_mxfp8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")


def test_tp1_moe_shape_registered():
    assert (H, I, E, TOPK) in mxfp4_moe_shapes()


@pytest.mark.parametrize("m", [1, 64, 2048, 8192])
def test_tp1_mxfp4_moe_accuracy_and_determinism(m):
    torch.manual_seed(m)
    dev = "cuda"
    router_w = torch.randn((E, H), dtype=torch.float32, device=dev) * 0.02
    bias = torch.randn((E,), dtype=torch.float32, device=dev) * 0.05
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13 = torch.randint(118, 124, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s2 = torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8, device=dev)
    sw13 = (torch.randn((2 * I, H), dtype=torch.bfloat16, device=dev) * 0.2).to(torch.float8_e4m3fn)
    ss13 = torch.randint(120, 126, (2 * I, H // 32), dtype=torch.uint8, device=dev)
    sw2 = (torch.randn((H, I), dtype=torch.bfloat16, device=dev) * 0.2).to(torch.float8_e4m3fn)
    ss2 = torch.randint(120, 126, (H, I // 32), dtype=torch.uint8, device=dev)

    weights = prepare_mxfp4_moe_weights(
        router_w, bias, w13, s13, w2, s2, sw13, ss13, sw2, ss2, top_k=TOPK, routed_scaling_factor=2.0
    )
    assert not isinstance(weights, str), weights

    x = torch.randn((m, H), dtype=torch.bfloat16, device=dev) * 0.25
    y1 = mxfp4_moe(x, weights)
    y2 = mxfp4_moe(x, weights)
    assert y1.shape == (m, H) and y1.dtype == torch.bfloat16
    assert torch.equal(y1, y2), "output must be bitwise deterministic"

    # Compare a 64-row slice against the torch reference on routed + shared
    rows = torch.arange(min(m, 64), device=dev)
    logits = torch.nn.functional.linear(x.float(), router_w)
    scores = torch.sigmoid(logits)
    ids = torch.topk(scores + bias, TOPK, dim=-1, sorted=True).indices
    chosen = torch.gather(scores, 1, ids)
    tw = (chosen / chosen.sum(dim=-1, keepdim=True)) * 2.0
    routed_ref = moe_reference(
        x, ids, tw, w13, s13, w2, s2, rows, x_mxfp4=True, intermediate="mxfp4"
    )
    gu = x[rows].float() @ dequant_mxfp8(sw13, ss13).t()
    g, u = gu[:, :I].clamp(max=7.0), gu[:, I:].clamp(-7.0, 7.0)
    sh_ref = (g * torch.sigmoid(1.702 * g) * (u + 1.0)) @ dequant_mxfp8(sw2, ss2).t()
    ref_out = routed_ref + sh_ref
    cos = torch.nn.functional.cosine_similarity(
        y1[rows].float().flatten(), ref_out.flatten(), dim=0
    ).item()
    assert cos > 0.999, f"M={m} cosine={cos}"


@pytest.mark.parametrize("m", [0, 1, 64, 2048])
def test_tp1_mxfp4_moe_return_partials(m):
    """Verify return_partials=True obeys the mxfp4_moe_common (slots, shared) tuple contract."""
    torch.manual_seed(m + 99)
    dev = "cuda"
    router_w = torch.randn((E, H), dtype=torch.float32, device=dev) * 0.02
    bias = torch.randn((E,), dtype=torch.float32, device=dev) * 0.05
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13 = torch.randint(118, 124, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s2 = torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8, device=dev)
    sw13 = (torch.randn((2 * I, H), dtype=torch.bfloat16, device=dev) * 0.2).to(torch.float8_e4m3fn)
    ss13 = torch.randint(120, 126, (2 * I, H // 32), dtype=torch.uint8, device=dev)
    sw2 = (torch.randn((H, I), dtype=torch.bfloat16, device=dev) * 0.2).to(torch.float8_e4m3fn)
    ss2 = torch.randint(120, 126, (H, I // 32), dtype=torch.uint8, device=dev)

    weights = prepare_mxfp4_moe_weights(
        router_w, bias, w13, s13, w2, s2, sw13, ss13, sw2, ss2, top_k=TOPK, routed_scaling_factor=2.0
    )
    assert not isinstance(weights, str), weights

    x = torch.randn((m, H), dtype=torch.bfloat16, device=dev) * 0.25
    res = mxfp4_moe(x, weights, return_partials=True)
    assert isinstance(res, tuple) and len(res) == 2
    slots, shared = res
    assert slots.shape == (m, TOPK, H) and slots.dtype == torch.bfloat16
    assert shared is not None and shared.shape == (m, H) and shared.dtype == torch.bfloat16
    if m > 0:
        reduced = mxfp4_moe(x, weights)
        recombined = sum_partials(slots).bfloat16() + shared
        assert torch.equal(recombined, reduced), f"M={m} partials sum + shared must match reduced output"
