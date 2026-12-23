# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer key LayerNorm + RoPE + e4m3 shuffled page-cache insert against ``reference.py``."""

import pytest
import torch
from amd_kernels.indexer.indexer_k_norm_rope_fp8_insert_d128_rot64_p64 import (
    indexer_k_norm_rope_insert,
    supports_indexer_k_norm_rope_insert,
)
from amd_kernels.indexer.indexer_k_norm_rope_fp8_insert_d128_rot64_p64.reference import (
    indexer_k_norm_rope_insert_ref,
)


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("needs gfx950")


def make(n, cs_dtype=torch.float32, seed=0, pages=64):
    g = torch.Generator().manual_seed(seed)
    k = (torch.randn((n, 128), generator=g) * 2).bfloat16().cuda()
    pos = torch.randint(0, 4000, (n,), generator=g).cuda()
    cs = torch.randn((4096, 64), generator=g).to(cs_dtype).cuda()
    nw = torch.randn(128, generator=g).cuda()
    nb = torch.randn(128, generator=g).cuda()
    slots = torch.randperm(pages * 64, generator=g)[:n].cuda()
    slots[::7] = -1
    cache = torch.zeros((pages, 64, 132), dtype=torch.uint8, device="cuda")
    return k, pos, cs, nw, nb, slots.long(), cache


@pytest.mark.parametrize("rot_start", [0, 64])
@pytest.mark.parametrize("cs_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [0, 1, 16, 48, 192])
@torch.inference_mode()
def test_matches_reference(n, rot_start, cs_dtype):
    require_gfx950()
    k, pos, cs, nw, nb, slots, cache = make(n, cs_dtype)
    assert supports_indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slots, cache, rot_start)
    cache_init = cache.clone()
    want, written = indexer_k_norm_rope_insert_ref(k, pos, cs, nw, nb, 1e-6, slots, cache_init, rot_start)
    got = indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slots, cache, rot_start)
    # compare written bytes: values codes mostly exact, scales within fp32 rounding
    gp = got.view(torch.uint8).view(got.shape[0], 8448)
    wp = want.view(torch.uint8).view(want.shape[0], 8448)
    page_mask = written.any(1)
    if page_mask.any():
        gv = gp[page_mask, :8192].view(torch.float8_e4m3fn).float()
        wv = wp[page_mask, :8192].view(torch.float8_e4m3fn).float()
        diff = (gp[page_mask, :8192] != wp[page_mask, :8192]).sum().item()
        assert diff <= max(4, 8192 * 2 * 12 // 10000), diff
        assert torch.allclose(gv, wv, rtol=0.15, atol=0.02), (gv - wv).abs().max()
        gs = gp[page_mask, 8192:].view(torch.float32)
        ws = wp[page_mask, 8192:].view(torch.float32)
        assert torch.allclose(gs[written[page_mask]], ws[written[page_mask]], rtol=1e-6, atol=1e-8)
        assert (gs[~written[page_mask]] == 0).all()
    # pages without writes untouched
    assert torch.equal(gp[~page_mask], wp[~page_mask])
    again = indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slots, got, rot_start)
    assert torch.equal(again, got)


@torch.inference_mode()
def test_cuda_graph_replay_and_no_compile(monkeypatch):
    require_gfx950()
    import flydsl.compiler as flyc

    k, pos, cs, nw, nb, slots, cache = make(64, torch.float32, seed=3)

    first = indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slots, cache.clone(), 0)
    torch.cuda.synchronize()
    compiled = []
    real = flyc.compile
    monkeypatch.setattr(flyc, "compile", lambda fn, *a, **k: compiled.append(fn) or real(fn, *a, **k))
    for n in (1, 16, 192):
        kn, posn, csn, nwn, nbn, slotsn, cachen = make(n, torch.float32, seed=n)
        indexer_k_norm_rope_insert(kn, posn, csn, nwn, nbn, 1e-6, slotsn, cachen, 0)
    assert not compiled
    cache2 = cache.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slots, cache2, 0)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cache2, first)
