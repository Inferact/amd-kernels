# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The router's sort and MXFP8 rows are the inputs of ``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``: its launches on
them give the same bits as the experts' own path (bf16 rows, its own sort and quant) on the router's top-8, or its
values to a rounding where that path runs the sorted decode launch and the router's sort does not fit it."""
import pytest
import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host as eh, mxfp4_experts
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import prefill as ep
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.kernel import H, I, TOPK, compile_experts, max_blocks
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import router_sigmoid_bias_top8_e256_h8192, shuffle_weight

from ..mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale
from .test_router import SCALE, make_x, require_gfx950

EOFF = 96


@pytest.fixture(scope="module")
def setup():
    require_gfx950()
    g = torch.Generator(device="cuda").manual_seed(7)
    w = (torch.randn(256, 8192, device="cuda", generator=g) * 0.02).bfloat16()
    bias = (torch.randn(256, device="cuda", generator=g) * 0.05).float()
    return shuffle_weight(w), bias, ExpertWeights.from_row_major(*make_experts()), make_norm_scale()


def experts_on_routing(r, w, ns, n):
    """The experts' launches fed with the router's outputs (no sort, no quant launch)."""
    dev = r.codes.device
    if n <= eh.PREFILL_ABOVE:
        bm, kw, pf1, ni, nb1, tn, pf2, nb2, hot, nwv, cw = eh.config_for(n)
        assert bm == r.block_m
        rows = r.ids.numel()
        q = torch.empty(rows * I, dtype=torch.uint8, device=dev)
        s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=dev)
        slots = torch.empty(n * 8 * 8192, dtype=torch.bfloat16, device=dev)
        out = torch.empty(n, 8192, dtype=torch.bfloat16, device=dev)
        exe = compile_experts(bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, hot=bool(hot & 1), nwv=nwv,
                              cw=cw, ne=w.n_experts, hot1=bool(hot & 2))
        _run_compiled(exe, r.codes.view(-1), r.scales.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                      w.w2_scale.view(-1), slots, out.view(-1), r.topk_ids.view(-1), r.topk_weights.view(-1), ns.view(-1),
                      r.ids, r.weights, r.block_experts, r.num_valid, eh.ready_counters(dev), n, rows,
                      max_blocks(n, bm, w.n_experts), eh._eps_bits(EPS), EOFF, torch.cuda.current_stream())
        return out
    # prefill launches: GEMM1 + GEMM2 into sorted rows, then the combine reads each route's row (``POS``, -1 where
    # not routed here), derived from the router's sort
    bm, pf1, ni, nb1, tn, pf2, nb2, nwv, afull, ks = eh.PREFILL_CONFIG
    assert bm == r.block_m
    rows = r.ids.numel()
    ids = r.ids.long()
    token, slot = ids & 0xFFFFFF, ids >> 24
    row = torch.arange(rows, device=dev)
    ok = (token < n) & (row < r.num_valid.long())
    pos = torch.full((n * TOPK,), -1, dtype=torch.int32, device=dev)
    pos[(token * TOPK + slot)[ok]] = row[ok].int()
    q = torch.empty(rows * I, dtype=torch.uint8, device=dev)
    s = torch.empty(rows * (I // 32), dtype=torch.uint8, device=dev)
    y = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    ssq = torch.empty((rows, H // tn), dtype=torch.float32, device=dev)
    stream = torch.cuda.current_stream()
    _run_compiled(ep.compile_gemms_sorted(bm=bm, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, nwv=nwv,
                                          ne=w.n_experts, afull=afull, ks=ks),
                  r.codes.view(-1), r.scales.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                  w.w2_scale.view(-1), y.view(torch.int32).view(-1), ssq.view(-1), r.ids, r.weights, r.block_experts,
                  r.num_valid, eh.prefill_ready_counters(dev, bm), n, rows, max_blocks(n, bm, w.n_experts), stream)
    out = torch.empty(n, 8192, dtype=torch.bfloat16, device=dev)
    _run_compiled(ep.compile_combine_sorted(parts=H // tn, ne=w.n_experts), r.topk_ids.int().view(-1),
                  r.topk_weights.float().view(-1), pos, ns.view(-1), y.view(torch.int32).view(-1), ssq.view(-1),
                  out.view(-1), n, rows, eh._eps_bits(EPS), EOFF, stream)
    return out


@pytest.mark.parametrize("n,same_bits", [(7, True), (72, True), (144, False), (200, False), (256, False), (288, True),
                                         (448, True), (449, False), (576, False), (577, True), (1024, True),
                                         (2048, True)])
def test_experts_take_the_routing(setup, n, same_bits):
    ws, bias, w, ns = setup
    x = make_x(n, 11)
    r = router_sigmoid_bias_top8_e256_h8192(x, ws, bias, SCALE, expert_offset=EOFF)
    got = experts_on_routing(r, w, ns, n)
    want = mxfp4_experts(x, None, w, r.topk_weights, r.topk_ids, ns, EPS, expert_offset=EOFF)
    torch.cuda.synchronize()
    if same_bits:
        assert torch.equal(got, want)
        return
    live = want.double().norm(dim=1) > 0
    assert live.any() and torch.equal(got.double().norm(dim=1) > 0, live)
    cos = torch.nn.functional.cosine_similarity
    assert cos(got.double().flatten(), want.double().flatten(), dim=0) >= 0.99999
    assert cos(got.double(), want.double(), dim=1)[live].min() >= 0.9999
