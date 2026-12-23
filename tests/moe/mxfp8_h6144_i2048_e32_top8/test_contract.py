# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Numerical contract of the MXFP8 routed MoE entry: quant bitwise, routing, routed experts
vs the torch reference, shared expert, reduction, graph replay."""

import pytest
import torch

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import (
    mxfp8_moe, mxfp8_moe_routed, route, shared_expert_forward)
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.quant import mxfp8_quant
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reference import (
    biased_topk_reference, mxfp8_quant_ref, reduce_slots_bf16_ref, shared_mxfp8_ref, w8a8_moe_ref)
from .workload import (E, H, I, TOPK, make_activation, make_routing, make_weights, replay_check,
                       require_gfx950)


@pytest.fixture(scope="module")
def weights():
    require_gfx950()
    return make_weights()


def _rel_l2(got, ref):
    return ((got - ref).norm() / ref.norm()).item()


def _ref_slots(x, raw, wt, ids):
    w13q, w13s, w2q, w2s = raw
    return w8a8_moe_ref(x, w13q, w13s, w2q, w2s, wt, ids)


def test_quant_bitwise(weights):
    x = make_activation(17, seed=3)
    q, s = mxfp8_quant(x)
    qr, sr = mxfp8_quant_ref(x)
    assert torch.equal(q, qr)
    assert torch.equal(s, sr)


@pytest.mark.parametrize("m", [1, 8, 17, 64, 257])
def test_route_matches_reference(weights, m):
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = route(x, w)
    logits = torch.nn.functional.linear(x.float(), w.router_weight)
    rw, rids, _ = biased_topk_reference(logits, w.correction_bias, TOPK, w.routed_scaling_factor)
    assert torch.equal(ids, rids.int())
    torch.testing.assert_close(wt.double(), rw, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("m", [1, 8, 16, 31, 32])
@pytest.mark.parametrize("skewed", [False, True])
def test_small_routed_contract(weights, m, skewed):
    raw = weights[0][0]
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = make_routing(m, seed=m, skewed=skewed)
    parts = mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    assert torch.isfinite(parts).all()
    assert torch.equal(parts, mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids))
    sub = min(m, 16)
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _ref_slots(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3


@pytest.mark.parametrize("m", [33, 64, 80, 128, 256, 512, 641, 1024, 2048])
@pytest.mark.parametrize("skewed", [False, True])
def test_fast_routed_contract(weights, m, skewed):
    raw = weights[0][0]
    _, w = weights
    x = make_activation(m, seed=m)
    wt, ids = make_routing(m, seed=m, skewed=skewed)
    parts = mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids)
    assert torch.isfinite(parts).all()
    assert torch.equal(parts, mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids))
    sub = min(m, 16)
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _ref_slots(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3


@pytest.mark.parametrize("m", [1, 64, 129, 321, 641, 2048])
def test_graph_replay(weights, m):
    _, w = weights
    x = make_activation(m, seed=5 * m)
    wt, ids = make_routing(m, seed=m)
    eager, replayed = replay_check(lambda: (mxfp8_moe_routed(x, w, topk_weights=wt, topk_ids=ids),))
    assert torch.equal(eager[0], replayed[0])


@pytest.mark.parametrize("m", [1, 8, 64, 257])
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


@pytest.mark.parametrize("m", [1, 64, 257])
def test_entry_contract(weights, m):
    raw, sraw, _, _ = weights[0]
    _, w = weights
    x = make_activation(m, seed=7 * m)
    parts, shared = mxfp8_moe(x, w, return_partials=True)
    out = mxfp8_moe(x, w)
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (m, H)
    assert torch.isfinite(out).all()
    wt, ids = route(x, w)
    sub = min(m, 16)
    got = sum(parts[:sub, k].float() for k in range(TOPK))
    ref = _ref_slots(x[:sub], raw, wt[:sub], ids[:sub])
    assert _rel_l2(got, ref) < 4e-3
    ssub = min(m, 16)
    sref = shared_mxfp8_ref(x[:ssub], *sraw)
    assert torch.nn.functional.cosine_similarity(shared[:ssub].float(), sref, dim=1).min().item() >= 0.999
    red = reduce_slots_bf16_ref(parts, shared).float()
    cos = torch.nn.functional.cosine_similarity(out.float(), red, dim=1)
    assert cos.min().item() >= 0.9999
