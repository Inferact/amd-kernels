# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""FP8 prefill indexer score against ``reference.py`` for ragged windows and non-page-multiple token counts."""

import pytest
import torch
from amd_kernels.indexer.fp8_prefill_score_d128_h32 import host
from amd_kernels.indexer.fp8_prefill_score_d128_h32.reference import LOGIT_RTOL, logits_reference


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def make_inputs(lengths, width=None, seed=0, out_extra=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(lengths) if width is None else width
    rows = sum(lengths)
    q = torch.randn((rows, 32, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    w = torch.randn(rows, 32, generator=gen, device="cuda") * 0.2
    k = torch.randn((tokens, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    ks_val = (torch.rand((tokens,), generator=gen, device="cuda") * 0.5 + 0.05)
    ks_t, ke_t = [], []
    off = 0
    for n in lengths:
        r = torch.arange(n, device="cuda")
        ks_t.append(off + torch.zeros(n, dtype=torch.int32, device="cuda"))
        ke_t.append((off + r + 1).to(torch.int32))
        off += n
    ks = torch.cat(ks_t) if ks_t else torch.zeros(0, dtype=torch.int32, device="cuda")
    ke = torch.cat(ke_t) if ke_t else torch.zeros(0, dtype=torch.int32, device="cuda")
    out = torch.full((rows, tokens + out_extra), 7.5, dtype=torch.float32, device="cuda")
    return dict(q_codes=q, weights=w, k_codes=k, k_scale=ks_val, ks=ks, ke=ke, out=out)


def run(inp):
    host.score_rows(**inp)
    torch.cuda.synchronize()
    return inp["out"]


@pytest.mark.parametrize("lengths", [
    [1],
    [7],
    [33, 64],
    [1, 15, 16, 17, 63, 64, 65],
    [130, 7, 257],
    [512],
    [1024, 128],
])
def test_matches_reference(lengths):
    require_gfx950()
    inp = make_inputs(lengths, seed=sum(lengths))
    out = run(inp)
    ref = logits_reference(inp["q_codes"], inp["weights"], inp["k_codes"], inp["k_scale"], inp["ks"], inp["ke"])
    for r in range(ref.shape[0]):
        lo, hi = int(inp["ks"][r]), int(inp["ke"][r])
        if hi <= lo:
            continue
        got = out[r, lo:hi]
        want = ref[r, lo:hi]
        tol = LOGIT_RTOL * want.abs().clamp(min=1.0)
        assert ((got - want).abs() <= tol).all(), (r, (got - want).abs().max().item())


def test_strided_output_and_empty_windows():
    require_gfx950()
    inp = make_inputs([33, 47], width=200, seed=5, out_extra=19)
    bad = torch.full((80, 237), 7.5, dtype=torch.float32, device="cuda")
    inp["out"] = bad[:, :200]
    out = run(inp)
    ref = logits_reference(inp["q_codes"], inp["weights"], inp["k_codes"], inp["k_scale"], inp["ks"], inp["ke"])
    for r in range(ref.shape[0]):
        lo, hi = int(inp["ks"][r]), int(inp["ke"][r])
        want = ref[r, lo:hi]
        got = out[r, lo:hi]
        tol = LOGIT_RTOL * want.abs().clamp(min=1.0)
        assert ((got - want).abs() <= tol).all(), r


def test_cuda_graph_replay():
    require_gfx950()
    inp = make_inputs([33, 64], seed=8)
    inp["out"] = torch.zeros_like(inp["out"])
    run(inp)
    first = inp["out"].clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        host.score_rows(**inp)
    inp["out"].fill_(0)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(inp["out"], first)


def test_no_compile_after_first_call(monkeypatch):
    require_gfx950()
    import flydsl.compiler as flyc

    inp = make_inputs([33], seed=9)
    run(inp)
    torch.cuda.synchronize()
    compiled = []
    real = flyc.compile
    monkeypatch.setattr(flyc, "compile", lambda fn, *a, **k: compiled.append(fn) or real(fn, *a, **k))
    for lengths in ([1], [7, 16], [64, 130], [256]):
        run(make_inputs(lengths, seed=sum(lengths)))
    assert not compiled


def test_prefill_topk_route_over_scorer_logits():
    require_gfx950()
    from amd_kernels.indexer import fp8_prefill_topk, fp8_prefill_topk_blocker
    from amd_kernels.indexer.mxfp4_prefill_topk_d128_h32_top2048.reference import reference_topk

    lengths = [33, 257]
    inp = make_inputs(lengths, seed=12)
    rows, width = inp["out"].shape
    pad = (-width) % 4
    inp["out"] = torch.zeros((rows, width + pad), dtype=torch.float32, device="cuda")[:, :width]
    out = run(inp)
    assert out.stride(0) % 4 == 0
    idx = torch.empty(rows, 2048, dtype=torch.int32, device="cuda")
    assert fp8_prefill_topk_blocker(out, inp["ks"], inp["ke"], idx) is None
    fp8_prefill_topk(out, inp["ks"], inp["ke"], idx)
    torch.cuda.synchronize()
    assert torch.equal(idx, reference_topk(out, inp["ks"], inp["ke"]))
