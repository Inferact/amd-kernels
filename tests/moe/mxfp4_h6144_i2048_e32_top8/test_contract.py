# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Numerical contract of the ported entry: quant bitwise, routing, routed experts vs the
torch reference, shared expert, reduction."""

import pytest
import torch

from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8 import mxfp4_moe, mxfp4_moe_routed, route, shared_expert_forward
from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8.quant import mxfp4_quant
from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8.reference import (
    biased_topk_reference, mxfp4_quant_ref, reduce_slots_bf16_ref, shared_mxfp8_ref, w4a4_moe_ref,
)

from .workload import (E, H, I, ROUTED_SCALING, TOPK, make_activation, make_routing, make_weights,
                       require_gfx950)


@pytest.fixture(scope="module")
def weights():
    require_gfx950()
    return make_weights()


def _slots_ref(x, raw, wt, ids):
    q, s = mxfp4_quant(x)
    return w4a4_moe_ref((q, s.view(torch.uint8)), *raw, wt, ids)


def _rel_l2(got, ref):
    return ((got - ref).norm() / ref.norm()).item()


def test_quant_bitwise(weights):
    x = make_activation(17, seed=3)
    q, s = mxfp4_quant(x)
    qr, sr = mxfp4_quant_ref(x)
    assert torch.equal(q, qr)
    assert torch.equal(s.view(torch.uint8), sr)


@pytest.mark.parametrize("m", [1, 8, 17, 64, 257])
def test_route_matches_reference(weights, m):
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = route(x, w)
    logits = torch.nn.functional.linear(x.float(), w.router_weight)
    rw, rids, vals = biased_topk_reference(logits, w.correction_bias, TOPK, w.routed_scaling_factor)
    assert torch.equal(ids, rids.int())
    torch.testing.assert_close(wt.double(), rw, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("m", [1, 2, 5, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 80, 96])
@pytest.mark.parametrize("skewed", [False, True])
def test_small_routed_contract(weights, m, skewed):
    raw = weights[0][0]
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = make_routing(m, seed=m, skewed=skewed)
    parts = mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    assert torch.isfinite(parts).all()
    assert torch.equal(parts, mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids))
    sub = min(m, 64)
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _slots_ref(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3


@pytest.mark.parametrize("m", [97, 128, 192, 257, 384, 512, 640, 641, 769, 1024, 2048])
@pytest.mark.parametrize("skewed", [False, True])
def test_prefill_routed_contract(weights, m, skewed):
    raw = weights[0][0]
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = make_routing(m, seed=m, skewed=skewed)
    parts = mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    assert torch.isfinite(parts).all()
    assert torch.equal(parts, mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids))
    sub = 64
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _slots_ref(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3


@pytest.mark.parametrize("m", [1, 8, 64, 128, 257, 641])
def test_shared_contract(weights, m):
    sraw = weights[0][1]
    _, w = weights
    x = make_activation(m, seed=3 * m)
    got = shared_expert_forward(x, w.shared_weights)
    assert torch.isfinite(got).all()
    sub = min(m, 16)
    ref = shared_mxfp8_ref(x[:sub], *sraw)
    cos = torch.nn.functional.cosine_similarity(got[:sub].float(), ref, dim=1)
    assert cos.min().item() >= 0.999, cos.min().item()


@pytest.mark.parametrize("m", [1, 8, 64, 257, 641])
def test_entry_contract(weights, m):
    raw, sraw, _, bias = weights[0]
    _, w = weights
    x = make_activation(m, seed=7 * m)
    parts, shared = mxfp4_moe(x, w, return_partials=True)
    out = mxfp4_moe(x, w)
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (m, H)
    assert torch.isfinite(out).all()
    wt, ids = route(x, w)
    sub = min(m, 64)
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _slots_ref(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3
    ssub = min(m, 16)
    sref = shared_mxfp8_ref(x[:ssub], *sraw)
    assert torch.nn.functional.cosine_similarity(shared[:ssub].float(), sref, dim=1).min().item() >= 0.999
    red = reduce_slots_bf16_ref(parts, shared).float()
    cos = torch.nn.functional.cosine_similarity(out.float(), red, dim=1)
    assert cos.min().item() >= 0.9999
