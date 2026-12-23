# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer query RoPE + e4m3 quant against ``reference.py`` at the served row counts; nothing compiles after warm-up."""

import pytest
import torch
from amd_kernels.indexer.q_rope_fp8_quant_h32_d128_rot64 import q_rope_fp8_quant, supports_q_rope_fp8_quant
from amd_kernels.indexer.q_rope_fp8_quant_h32_d128_rot64.reference import q_rope_fp8_quant_ref

ROWS = [1, 16, 48, 96, 192, 384, 768]
WSCALE = 0.0883883476483184 * 32**-0.5


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("needs gfx950")


def make(n, cs_dtype=torch.float32, w_dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn((n, 32, 128), generator=g) * 2).bfloat16().cuda()
    q[0, 1, 5] = 3e4 if n > 0 else q[0, 1, 5]
    pos = torch.randint(0, 4000, (n,), generator=g).cuda()
    cs = torch.randn((4096, 64), generator=g).to(cs_dtype).cuda()
    w = torch.randn((n, 32), generator=g).to(w_dtype).cuda()
    return q, pos, cs, w


@pytest.mark.parametrize("rot_start", [0, 64])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", ROWS)
@torch.inference_mode()
def test_matches_reference(n, rot_start, cs_dtype, w_dtype):
    require_gfx950()
    q, pos, cs, w = make(n, cs_dtype, w_dtype)
    assert supports_q_rope_fp8_quant(q, pos, cs, w, WSCALE, rot_start)
    want_q, want_w = q_rope_fp8_quant_ref(q, pos, cs, w, WSCALE, rot_start)
    got_q, got_w = q_rope_fp8_quant(q, pos, cs, w, WSCALE, rot_start)
    # both e4m3 codes: exact except a rare 1-step boundary from fp32 op order
    gb = got_q.view(torch.uint8).int()
    wb = want_q.view(torch.uint8).int()
    diff = (gb != wb).sum().item()
    assert diff <= max(2, n * 32 * 128 // 10000), (diff, (gb != wb).nonzero()[:5])
    # any differing code is one e4m3 step away
    gv = got_q.float()
    wv = want_q.float()
    assert torch.allclose(gv, wv, rtol=0.15, atol=0.02), (gv - wv).abs().max()
    assert torch.allclose(got_w, want_w, rtol=1e-6, atol=1e-8), (got_w - want_w).abs().max()
    again_q, again_w = q_rope_fp8_quant(q, pos, cs, w, WSCALE, rot_start)
    assert torch.equal(again_q.view(torch.uint8), got_q.view(torch.uint8))
    assert torch.equal(again_w, got_w)


@torch.inference_mode()
def test_cuda_graph_replay_and_no_compile(monkeypatch):
    require_gfx950()
    import flydsl.compiler as flyc

    q, pos, cs, w = make(64, torch.float32, torch.bfloat16, seed=3)
    got_q, got_w = q_rope_fp8_quant(q, pos, cs, w, WSCALE, 0)
    torch.cuda.synchronize()
    compiled = []
    real = flyc.compile
    monkeypatch.setattr(flyc, "compile", lambda fn, *a, **k: compiled.append(fn) or real(fn, *a, **k))
    for n in (1, 16, 96, 192, 768):
        qn, posn, csn, wn = make(n, torch.float32, torch.bfloat16, seed=n)
        q_rope_fp8_quant(qn, posn, csn, wn, WSCALE, 0)
    assert not compiled
    out_q = torch.empty_like(got_q)
    out_w = torch.empty_like(got_w)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_rope_fp8_quant(q, pos, cs, w, WSCALE, 0, out_q, out_w)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_q.view(torch.uint8), got_q.view(torch.uint8))
    assert torch.equal(out_w, got_w)
