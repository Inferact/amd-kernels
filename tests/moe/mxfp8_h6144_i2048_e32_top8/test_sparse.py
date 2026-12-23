# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sparse local-slot routed MoE contract (EP8 local-id patterns): invalid ids dropped,
same result as routing non-local slots to local 0 with weight 0, deterministic and graph safe."""

import pytest
import torch

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import (
    mxfp8_moe_local, mxfp8_moe_routed)
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reference import w8a8_moe_ref
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reduce import reduce_slots
from .workload import (E, H, TOPK, make_activation, make_weights, replay_check, require_gfx950)


@pytest.fixture(scope="module")
def weights():
    require_gfx950()
    return make_weights()


def _ep8_routing(m, seed=9000, zero_weight=False):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    gids = torch.rand((m, 256), device="cuda", generator=g).topk(TOPK).indices.int()
    gwt = torch.rand((m, TOPK), device="cuda", generator=g) + 0.5
    gwt = (gwt / gwt.sum(1, keepdim=True) * 2.5).float()
    if zero_weight:
        gwt[:, 0] = 0.0
    valid = gids < E
    lid = torch.where(valid, gids, -1).int().contiguous()
    fid = torch.where(valid, gids, 0).int().contiguous()
    fwt = torch.where(valid, gwt, torch.zeros_like(gwt)).contiguous()
    return lid, gwt.contiguous(), fid, fwt


def _rel_l2(got, ref):
    return ((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("m", [1, 8, 16, 32, 33, 64, 128, 257, 640, 641, 1024, 2048])
@pytest.mark.parametrize("zero_weight", [False, True])
def test_sparse_local_contract(weights, m, zero_weight):
    raw = weights[0][0]
    _, w = weights
    x = make_activation(m, seed=m)
    lid, gwt, fid, fwt = _ep8_routing(m, zero_weight=zero_weight)
    got = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=lid)
    assert torch.isfinite(got).all()
    assert torch.equal(got, mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=lid))
    fixed = reduce_slots(mxfp8_moe_routed(x, w, topk_weights=fwt, topk_ids=fid))
    assert torch.equal(got, fixed)
    sub = min(m, 16)
    ref = w8a8_moe_ref(x[:sub], raw[0], raw[1], raw[2], raw[3], fwt[:sub], fid[:sub])
    nz = ref.float().norm(dim=-1) > 1e-6
    if nz.any():
        assert _rel_l2(got[:sub][nz], ref[nz]) < 4e-3
    if (~nz).any():
        assert got[:sub][~nz].float().abs().max().item() < 1e-6


def test_all_invalid_rows_are_zero(weights):
    _, w = weights
    for m in (1, 16, 64, 641):
        x = make_activation(m, seed=17 + m)
        wt = torch.ones((m, TOPK), device="cuda", dtype=torch.float32)
        ids_neg = torch.full((m, TOPK), -1, device="cuda", dtype=torch.int32)
        ids_hi = torch.full((m, TOPK), E, device="cuda", dtype=torch.int32)
        for ids in (ids_neg, ids_hi):
            out = mxfp8_moe_local(x, w, topk_weights=wt, topk_ids=ids)
            assert tuple(out.shape) == (m, H) and out.dtype == torch.bfloat16
            assert torch.count_nonzero(out) == 0


def test_mixed_valid_invalid_rows(weights):
    _, w = weights
    m = 128
    x = make_activation(m, seed=31)
    lid, gwt, fid, fwt = _ep8_routing(m, seed=700)
    lid[: m // 2] = -1
    fwt[: m // 2] = 0.0
    out = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=lid)
    assert torch.count_nonzero(out[: m // 2]) == 0
    fixed = reduce_slots(mxfp8_moe_routed(x, w, topk_weights=fwt, topk_ids=fid))
    assert torch.equal(out, fixed)


@pytest.mark.parametrize("m", [1, 64, 257, 641, 2048])
def test_sparse_graph_replay(weights, m):
    _, w = weights
    x = make_activation(m, seed=5 * m)
    lid, gwt, _, _ = _ep8_routing(m, seed=1200)
    eager, replayed = replay_check(
        lambda: (mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=lid),))
    assert torch.equal(eager[0], replayed[0])

def _ep8_map(offset=100):
    emap = torch.full((256,), -1, device="cuda", dtype=torch.int32)
    emap[offset : offset + E] = torch.arange(E, device="cuda", dtype=torch.int32)
    return emap


def _to_global(lid, offset=100):
    return torch.where(lid >= 0, lid + offset, lid).int().contiguous()


@pytest.mark.parametrize("m", [1, 8, 16, 24, 32, 33, 64, 128, 257, 641, 2048])
def test_map_ids_and_out_match_local(weights, m):
    _, w = weights
    x = make_activation(m, seed=77 + m)
    lid, gwt, fid, fwt = _ep8_routing(m, seed=1900)
    emap = _ep8_map()
    gids = _to_global(lid)
    local = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=lid)
    mapped = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=gids, expert_map=emap)
    assert torch.equal(local, mapped)
    out = torch.empty((m, H), device="cuda", dtype=torch.bfloat16)
    ret = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=gids, expert_map=emap, out=out)
    assert ret.data_ptr() == out.data_ptr()
    fixed = reduce_slots(mxfp8_moe_routed(x, w, topk_weights=fwt, topk_ids=fid))
    assert torch.equal(out, fixed)


def test_map_ids_invalid_global_and_unmapped(weights):
    _, w = weights
    m = 64
    x = make_activation(m, seed=91)
    lid, gwt, _, _ = _ep8_routing(m, seed=1919)
    gids = _to_global(lid)
    emap = torch.full((256,), -1, device="cuda", dtype=torch.int32)  # every global id unmapped
    out = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=gids, expert_map=emap)
    assert torch.count_nonzero(out) == 0
    bad = torch.full((m, TOPK), 300, device="cuda", dtype=torch.int32)
    out = mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=bad, expert_map=emap)
    assert torch.count_nonzero(out) == 0


def test_map_ids_graph_replay(weights):
    _, w = weights
    m = 128
    x = make_activation(m, seed=123)
    lid, gwt, _, _ = _ep8_routing(m, seed=1918)
    gids = _to_global(lid)
    emap = _ep8_map()
    eager, replayed = replay_check(
        lambda: (mxfp8_moe_local(x, w, topk_weights=gwt, topk_ids=gids, expert_map=emap),))
    assert torch.equal(eager[0], replayed[0])

