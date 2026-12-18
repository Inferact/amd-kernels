# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""swa_decode_bf16kv against reference.py: Ergo's sliding-window layers at TP8 (8 query / 1 KV head, window 512),
speculative verify blocks of 7 / 8 / 9 rows (and 1 / 4), 1..32 requests (every launch plan), page 32 (vLLM's kernel
block) and 64, short and long contexts, graph padding, determinism and CUDA graph replay."""

import pytest
import torch
from amd_kernels.attention.swa_decode_bf16kv_gqa8_d128 import swa_decode_bf16kv
from amd_kernels.attention.swa_decode_bf16kv_gqa8_d128.reference import D, HG, TOK, check_close, decode_reference

W = 512
SM_SCALE = D**-0.5


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def make_batch(reqs, ql, gen, page=32, hkv=1, pad=0, short=False, ragged=False):
    """A verify batch: ``reqs`` live requests (contexts 30K..300K, or 0..700 when ``short``) and ``pad`` graph-padding
    requests (seq_len 0, no rows). Only the window's pages are mapped; every other block-table entry is the null
    page 0, filled with NaN (a read of it would show)."""
    ctx = torch.randint(0, 700, (reqs,), generator=gen) if short else torch.randint(30000, 300000, (reqs,), generator=gen)
    qlens = torch.randint(1, ql + 1, (reqs,), generator=gen) if ragged else torch.full((reqs,), ql)
    seq = ctx + qlens
    nblk = int((seq.max() + page - 1) // page)
    win_pages = [(int(s) + page - 1) // page - max(0, int(c) - W + 1) // page for c, s in zip(ctx, seq)]
    n_pages = sum(win_pages) + 1
    pool = torch.randn((n_pages, hkv, page, TOK), generator=gen).bfloat16()
    pool[0] = float("nan")
    bt = torch.zeros((reqs + pad, nblk), dtype=torch.int32)
    ids = torch.randperm(n_pages - 1, generator=gen) + 1
    k = 0
    for r in range(reqs):
        lo = max(0, int(ctx[r]) - W + 1) // page
        bt[r, lo:lo + win_pages[r]] = ids[k:k + win_pages[r]].int()
        k += win_pages[r]
    seq_lens = torch.cat([seq, torch.zeros(pad, dtype=seq.dtype)]).int()
    qsl = torch.zeros(reqs + pad + 1, dtype=torch.int32)
    qsl[1:reqs + 1] = torch.cumsum(qlens, 0).int()
    qsl[reqs + 1:] = qsl[reqs]
    rows = int(qsl[-1])
    q = (torch.randn((rows, HG * hkv, D), generator=gen) * 1.5).bfloat16()
    return [t.cuda() for t in (pool, bt, seq_lens, qsl, q)]


def check(out, batch, causal, name, window=W):
    pool, bt, seq_lens, qsl, q = batch
    ref = decode_reference(q, pool, bt, seq_lens, qsl, SM_SCALE, window, causal)
    starts = qsl.tolist()
    for r, s in enumerate(seq_lens.tolist()):
        lo, hi = starts[r], starts[r + 1]
        if hi > lo and s >= hi - lo:
            for h in range(pool.shape[1]):
                sl = (slice(lo, hi), slice(HG * h, HG * (h + 1)))
                check_close(out[sl], ref[sl], f"{name} request {r} KV head {h}")


CASES = [  # (rows per request, requests): every launch plan (<= 12, <= 20, > 20 requests)
    (7, 1), (7, 3), (7, 12), (7, 13), (7, 32), (9, 1), (9, 8), (9, 20), (9, 21), (9, 32), (8, 16), (1, 5), (4, 9),
]


@pytest.mark.parametrize("ql,reqs", CASES)
@pytest.mark.parametrize("page", [32, 64])
@torch.inference_mode()
def test_contract(ql, reqs, page):
    require_gfx950()
    gen = torch.Generator().manual_seed(ql * 100 + reqs + page)
    batch = make_batch(reqs, ql, gen, page, pad=3)
    pool, bt, seq_lens, qsl, q = batch
    out = torch.full_like(q, 7.0)
    swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, ql, SM_SCALE, W, True, out)
    check(out, batch, True, f"ql{ql} R{reqs} p{page}")


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("ql,reqs", [(7, 6), (9, 20), (9, 30)])
@torch.inference_mode()
def test_short_ragged(ql, reqs, causal):
    """Contexts shorter than the window, mixed rows per request (padding rows of a CUDA graph batch)."""
    require_gfx950()
    gen = torch.Generator().manual_seed(ql + reqs)
    batch = make_batch(reqs, ql, gen, short=True, ragged=True, pad=2)
    pool, bt, seq_lens, qsl, q = batch
    out = torch.full_like(q, 7.0)
    swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, ql, SM_SCALE, W, causal, out)
    check(out, batch, causal, f"short ql{ql} R{reqs}")


@pytest.mark.parametrize("window", [64, 300])
@torch.inference_mode()
def test_smaller_window(window):
    require_gfx950()
    gen = torch.Generator().manual_seed(window)
    batch = make_batch(5, 7, gen)
    pool, bt, seq_lens, qsl, q = batch
    out = swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, 7, SM_SCALE, window, True)
    check(out, batch, True, f"window {window}", window)


@torch.inference_mode()
def test_deterministic():
    require_gfx950()
    for reqs in (2, 20, 30):
        gen = torch.Generator().manual_seed(reqs)
        pool, bt, seq_lens, qsl, q = make_batch(reqs, 9, gen)
        a = swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, 9, SM_SCALE, W, True)
        b = swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, 9, SM_SCALE, W, True)
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("reqs", [4, 18, 32])
@torch.inference_mode()
def test_graph_replay(reqs):
    """Captured once on static buffers, replayed on new requests: the eager call's bits."""
    require_gfx950()
    ql = 7
    gen = torch.Generator().manual_seed(1000 + reqs)
    batches = [make_batch(reqs, ql, gen) for _ in range(3)]
    width = max(b[1].shape[1] for b in batches)
    pool = torch.cat([b[0] for b in batches])
    offs = [0, batches[0][0].shape[0], batches[0][0].shape[0] + batches[1][0].shape[0]]
    bts = []
    for b, o in zip(batches, offs):
        t = torch.zeros((reqs, width), dtype=torch.int32, device="cuda")
        t[:, :b[1].shape[1]] = torch.where(b[1] > 0, b[1] + o, b[1])
        bts.append(t)
    s_bt, s_seq, s_qsl, s_q = bts[0].clone(), batches[0][2].clone(), batches[0][3].clone(), batches[0][4].clone()
    out = torch.empty_like(s_q)
    swa_decode_bf16kv(s_q, pool, s_bt, s_seq, s_qsl, ql, SM_SCALE, W, True, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        swa_decode_bf16kv(s_q, pool, s_bt, s_seq, s_qsl, ql, SM_SCALE, W, True, out)
    for b, t in zip(batches, bts):
        s_bt.copy_(t), s_seq.copy_(b[2]), s_qsl.copy_(b[3]), s_q.copy_(b[4])
        g.replay()
        torch.cuda.synchronize()
        eager = swa_decode_bf16kv(b[4], pool, t, b[2], b[3], ql, SM_SCALE, W, True)
        assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
        check(out, [pool, t, b[2], b[3], b[4]], True, f"graph R{reqs}")


@torch.inference_mode()
def test_q_from_fused_qkv():
    """q as vLLM passes it: the first 1024 columns of the [rows, 1280] qkv output (row stride 1280)."""
    require_gfx950()
    gen = torch.Generator().manual_seed(77)
    pool, bt, seq_lens, qsl, q = make_batch(10, 9, gen)
    qkv = torch.randn((q.shape[0], 1280), device="cuda").bfloat16()
    qkv[:, :1024] = q.view(q.shape[0], -1)
    qv = qkv[:, :1024].view(-1, HG, D)
    assert not qv.is_contiguous()
    a = swa_decode_bf16kv(qv, pool, bt, seq_lens, qsl, 9, SM_SCALE, W, True)
    b = swa_decode_bf16kv(q, pool, bt, seq_lens, qsl, 9, SM_SCALE, W, True)
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))
