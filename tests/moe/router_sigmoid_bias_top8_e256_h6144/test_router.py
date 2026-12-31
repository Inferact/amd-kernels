# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The all-experts routing launch against ``reference.py``: every row count of its tiers, both row blocks, rows that
grow and shrink in a tier, padding, tied and NaN rows, repeated calls and CUDA-graph replay on refreshed rows, the
launch without the sort (alone and between calls with it) and the family's prepared handle."""
import pytest
import torch

from amd_kernels.moe.router_sigmoid_bias_top8_e256_h6144 import (make_routing, router_sigmoid_bias_top8_e256_h6144,
                                                                  shuffle_weight, unshuffle_weight)
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h6144.reference import (E, H, NS, logits_reference, quantize_mxfp8,
                                                                           scale_index, sigmoid_reference,
                                                                           sort_reference, top8_margin, top8_reference)

SCALE = 2.5
ROWS = (1, 2, 3, 4, 7, 8, 12, 15, 16, 17, 20, 24, 28, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64)
TIE = 1e-5  # choices this close may swap order (or, at the 8th / 9th, membership) with the kernel's fp32 sums


def _random_gate():
    g = torch.Generator().manual_seed(0)
    return (torch.randn(E, H, generator=g) * 0.02).bfloat16(), torch.randn(E, generator=g) * 0.05, torch.ones(H)


@pytest.fixture(scope="module")
def gate():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("gfx950 only")
    w, bias, norm = _random_gate()
    w = w.cuda()
    return w, shuffle_weight(w), bias.cuda(), norm.cuda()


def make_x(n, seed, norm):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(n, H, device="cuda", generator=g) * norm).bfloat16()
    x[seed % n, 64:96] = 0  # an all-zero 32-block
    return x


def fill(out):
    """Garbage in every output, so a word the launch fails to write cannot pass."""
    for f in ("topk_weights", "topk_ids", "ids", "weights", "block_experts", "num_valid", "codes", "scales",
              "sorted_scales", "accumulator"):
        if getattr(out, f) is not None:
            getattr(out, f).view(torch.uint8).fill_(0xA5)
    return out


def check_top8(r, x, w, bias):
    """The top-8 and the row-major MXFP8 rows; returns the reference scales."""
    lg = logits_reference(x, w)
    rw, ri = top8_reference(lg, bias, SCALE)
    choice = sigmoid_reference(lg) + bias
    in_order = ((choice.gather(1, r.topk_ids.long()) - choice.gather(1, ri.long())).abs() < TIE).all(1)
    assert (in_order | (top8_margin(lg, bias) < TIE)).all()
    ki, ko = r.topk_ids.sort(1)
    si, so = ri.sort(1)
    assert (ki[:, 1:] != ki[:, :-1]).all()
    same = (ki == si).all(1)
    rel = ((r.topk_weights.gather(1, ko) - rw.gather(1, so)).abs() / rw.gather(1, so).abs())[same]
    assert rel.numel() == 0 or rel.max().item() < 2e-6
    codes, scales = quantize_mxfp8(x)
    assert torch.equal(r.codes, codes) and torch.equal(r.scales, scales)
    return scales


def check(r, x, w, bias):
    scales = check_top8(r, x, w, bias)
    ids, wts, eids, nv, route_row = sort_reference(r.topk_ids, r.topk_weights, r.block_m)
    v = int(nv[0])
    assert torch.equal(r.num_valid, nv)
    assert torch.equal(r.ids[:v], ids) and torch.equal(r.weights[:v], wts)
    assert torch.equal(r.block_experts[:v // r.block_m], eids)
    got = r.sorted_scales.view(-1)[scale_index(route_row)]
    assert torch.equal(got, scales.repeat_interleave(8, 0))
    # nothing past the valid rows is written
    for f, end in (("ids", v), ("weights", v), ("block_experts", v // r.block_m)):
        assert (getattr(r, f)[end:].view(torch.uint8) == 0xA5).all(), f
    written = torch.zeros(r.sorted_scales.numel(), dtype=torch.bool, device=x.device)
    written[scale_index(route_row).reshape(-1)] = True
    assert (r.sorted_scales.view(-1)[~written] == 0xA5).all()
    assert r.accumulator is None or (r.accumulator.view(torch.int16) == 0).all()


@pytest.mark.parametrize("block_m", (16, 32))
@pytest.mark.parametrize("n", ROWS)
def test_matches_reference(gate, n, block_m):
    w, ws, bias, norm = gate
    for seed in range(4):
        x = make_x(n, seed, norm)
        out = fill(make_routing(n, x.device, block_m))
        check(router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out), x, w, bias)


@pytest.mark.parametrize("block_m", (16, 32))
@pytest.mark.parametrize("n", (1, 16, 17, 33, 64))
def test_sort_without_the_accumulator(gate, n, block_m):
    w, ws, bias, norm = gate
    x = make_x(n, 6, norm)
    out = fill(make_routing(n, x.device, block_m, accumulator=False))
    check(router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out), x, w, bias)


@pytest.mark.parametrize("sort", (True, False))
@pytest.mark.parametrize("n", (3, 16, 20, 33, 64))
def test_padding_rows_and_ties(gate, n, sort):
    """The last rows are zero (the padding of a CUDA graph's row count) and the bias has a few values only: choices
    tie, and the lower ids win."""
    w, ws, bias, norm = gate
    bias = (bias * 20).round() / 20
    x = make_x(n, 7, norm)
    x[-2:] = 0
    out = fill(make_routing(n, x.device, sort=sort))
    r = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out, sort=sort)
    (check if sort else check_top8)(r, x, w, bias)
    assert torch.equal(r.topk_ids[-2:], top8_reference(logits_reference(x, w), bias, SCALE)[1][-2:])


@pytest.mark.parametrize("sort", (True, False))
@pytest.mark.parametrize("n", (4, 17, 64))
def test_nan_row_leaves_the_others(gate, n, sort):
    w, ws, bias, norm = gate
    x = make_x(n, 8, norm)
    want = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, sort=sort)
    x[1] = float("nan")
    out = fill(make_routing(n, x.device, sort=sort))
    r = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out, sort=sort)
    others = torch.arange(n, device=x.device) != 1
    for f in ("topk_weights", "topk_ids", "codes", "scales"):
        assert torch.equal(getattr(r, f)[others], getattr(want, f)[others]), f
    nan_ids = r.topk_ids[1].sort()[0]
    assert (nan_ids[1:] != nan_ids[:-1]).all() and nan_ids[0] >= 0 and nan_ids[-1] < E
    if not sort:
        return
    ids, _, eids, nv, _ = sort_reference(r.topk_ids, r.topk_weights, r.block_m)
    assert torch.equal(r.num_valid, nv) and torch.equal(r.ids[:len(ids)], ids)
    assert torch.equal(r.block_experts[:len(eids)], eids)


def test_same_experts_for_every_token(gate):
    """Every row the same: 8 experts take all the routes (the longest per-expert runs)."""
    w, ws, bias, norm = gate
    for n in (16, 33, 64):
        x = make_x(1, 5, norm).expand(n, H).contiguous()
        out = fill(make_routing(n, x.device))
        check(router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out), x, w, bias)


def test_rows_grow_and_shrink_in_a_tier(gate):
    """Calls of one row tier with different M reuse its workspace (the parity hand-off must hold)."""
    w, ws, bias, norm = gate
    for i, n in enumerate((4, 8, 1, 16, 4, 12, 16, 3, 20, 32, 17, 33, 48, 64, 49, 64, 4) * 3):
        x = make_x(n, 10 + i, norm)
        out = fill(make_routing(n, x.device))
        check(router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out), x, w, bias)


@pytest.mark.parametrize("n", (1, 4, 8, 16, 32, 48, 64))
def test_graph_replay(gate, n):
    """Back-to-back calls of one graph on refreshed rows: each equals the reference and the eager call bit for bit."""
    w, ws, bias, norm = gate
    calls = 5
    xs = [make_x(n, 100 + i, norm) for i in range(calls)]
    outs = [make_routing(n, xs[0].device) for _ in range(calls)]
    router_sigmoid_bias_top8_e256_h6144(xs[0], ws, bias, SCALE, out=outs[0])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, o in zip(xs, outs):
            router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=o)
    for rnd in range(6):
        for i, x in enumerate(xs):
            x.copy_(make_x(n, 1000 * rnd + i, norm))
            fill(outs[i])
        g.replay()
        torch.cuda.synchronize()
        for x, o in zip(xs, outs):
            check(o, x, w, bias)
            e = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=fill(make_routing(n, x.device)))
            for f in ("topk_weights", "topk_ids", "ids", "weights", "num_valid", "codes", "scales", "sorted_scales"):
                assert torch.equal(getattr(e, f).view(torch.uint8), getattr(o, f).view(torch.uint8)), f


def test_prepared_entry(gate):
    """``prepare_expert_routing`` gives the launch's bits; its buffers come from ``make_out``."""
    import amd_kernels.moe as moe

    w, ws, bias, norm = gate
    h = moe.prepare_expert_routing(w, bias, 8, SCALE)
    assert not isinstance(h, str), h
    for n in (1, 8, 64):
        x = make_x(n, n, norm)
        a, b = h(x, out=h.make_out(n)), router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE)
        v = int(b.num_valid[0])
        assert torch.equal(a.num_valid, b.num_valid) and torch.equal(a.ids[:v], b.ids[:v])
        assert torch.equal(a.topk_ids, b.topk_ids) and torch.equal(a.codes, b.codes)


@pytest.mark.parametrize("n", ROWS)
def test_no_sort_matches_reference(gate, n):
    w, ws, bias, norm = gate
    for seed in range(4):
        x = make_x(n, seed, norm)
        out = fill(make_routing(n, x.device, sort=False))
        r = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=out, sort=False)
        assert r.ids is None and r.sorted_scales is None and r.accumulator is None
        check_top8(r, x, w, bias)


def test_modes_interleave(gate):
    """Calls with and without the sort in one row tier: each mode's parity hand-off holds."""
    w, ws, bias, norm = gate
    for i, n in enumerate((4, 8, 16, 1, 12, 33, 64, 49, 3) * 3):
        x = make_x(n, 300 + i, norm)
        sort = (i * 7) % 3 != 0
        r = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=fill(make_routing(n, x.device, sort=sort)),
                                                sort=sort)
        (check if sort else check_top8)(r, x, w, bias)


@pytest.mark.parametrize("n", (1, 8, 16, 32, 48, 64))
def test_no_sort_graph_replay(gate, n):
    w, ws, bias, norm = gate
    calls = 4
    xs = [make_x(n, 200 + i, norm) for i in range(calls)]
    outs = [make_routing(n, xs[0].device, sort=False) for _ in range(calls)]
    router_sigmoid_bias_top8_e256_h6144(xs[0], ws, bias, SCALE, out=outs[0], sort=False)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, o in zip(xs, outs):
            router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, out=o, sort=False)
    for rnd in range(4):
        for i, x in enumerate(xs):
            x.copy_(make_x(n, 2000 * rnd + i, norm))
            fill(outs[i])
        g.replay()
        torch.cuda.synchronize()
        for x, o in zip(xs, outs):
            check_top8(o, x, w, bias)
            e = router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, sort=False)
            for f in ("topk_weights", "topk_ids", "codes", "scales"):
                assert torch.equal(getattr(e, f).view(torch.uint8), getattr(o, f).view(torch.uint8)), f


def test_prepared_entry_no_sort(gate):
    import amd_kernels.moe as moe

    w, ws, bias, norm = gate
    h = moe.prepare_expert_routing(w, bias, 8, SCALE, sort=False, expert_offset=96)  # the offset has no effect
    assert not isinstance(h, str), h
    for n in (1, 8, 64):
        x = make_x(n, n, norm)
        a, b = h(x, out=h.make_out(n)), router_sigmoid_bias_top8_e256_h6144(x, ws, bias, SCALE, sort=False)
        assert torch.equal(a.topk_ids, b.topk_ids) and torch.equal(a.topk_weights, b.topk_weights)
        assert torch.equal(a.codes, b.codes) and torch.equal(a.scales, b.scales)


def test_shuffle_is_a_permutation():
    w = _random_gate()[0]
    assert torch.equal(unshuffle_weight(shuffle_weight(w)), w)


def test_scale_index_is_injective():
    idx = scale_index(torch.arange(96)).reshape(-1)
    assert idx.unique().numel() == 96 * NS and int(idx.max()) == 96 * NS - 1
