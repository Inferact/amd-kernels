# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Paged FP8-KV prefill attention against its reference: served chunk sizes over long prefixes, ragged batches,
every split count, far pages (> 4 GiB into the cache), NaN bytes in unused page rows, graph replay, determinism."""

import pytest
import torch

from amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32 import fp8kv_prefill, fp8kv_prefill_reference
from amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32.reference import COS_MIN, REL_L2_TOL

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx950 only",
)

H, D, PAGE = 8, 128, 32
SCALE = D**-0.5
FP8 = torch.float8_e4m3fn


def _problem(seqs, seed=0, extra_pages=16, nan_fill=True, page_offset=0):
    """seqs: [(new tokens, prefix)]. Pages shuffled; unused rows of every page hold e4m3 NaN bytes."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    lens = [n + p for n, p in seqs]
    need = sum(-(-L // PAGE) for L in lens)
    total = need + extra_pages
    kv = torch.full((page_offset + total, 1, PAGE, 2 * D), 0x7F, dtype=torch.uint8, device="cuda")
    kv[page_offset:] = torch.randn(total, 1, PAGE, 2 * D, device="cuda", generator=g).to(FP8).view(torch.uint8)
    perm = page_offset + torch.randperm(total, device="cuda", generator=g)[:need]
    width = max(-(-L // PAGE) for L in lens) + 4
    bt = torch.zeros(len(seqs), width, dtype=torch.int32, device="cuda")
    i = 0
    for b, L in enumerate(lens):
        np_ = -(-L // PAGE)
        bt[b, :np_] = perm[i:i + np_].int()
        if nan_fill:
            # rows past the sequence end in its last page, and the table entries past it, point at NaN bytes
            kv[perm[i + np_ - 1], 0, L - (np_ - 1) * PAGE:] = 0x7F
            bt[b, np_:] = int(perm[i + np_ - 1])
        i += np_
    cu = torch.tensor([0] + list(torch.tensor([n for n, _ in seqs]).cumsum(0).tolist()), dtype=torch.int32,
                      device="cuda")
    T = int(cu[-1])
    q = (torch.randn(T, H, D, device="cuda", generator=g) * 1.5).to(FP8)
    sl = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return q, kv, bt, cu, sl, max(n for n, _ in seqs), max(lens)


def _check(out, ref, cu, rows=None):
    for b in range(len(cu) - 1):
        spans = [(0, int(cu[b + 1] - cu[b]))] if rows is None else rows[b]
        for a, e in spans:
            o = out[int(cu[b]) + a:int(cu[b]) + e].float()
            r = ref[int(cu[b]) + a:int(cu[b]) + e].float()
            assert torch.isfinite(o).all()
            cos = torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item()
            rel = ((o - r).norm() / r.norm()).item()
            assert cos >= COS_MIN and rel <= REL_L2_TOL, (b, a, e, cos, rel)


def _run(q, kv, bt, cu, sl, mq, mk, splits=None, descale=(1.0, 1.0, 1.0)):
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    d = [torch.tensor([x], dtype=torch.float32, device="cuda") for x in descale]
    fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, *d, SCALE, splits=splits)
    return out


@pytest.mark.parametrize("new,prefix", [(512, 0), (2048, 0), (2048, 32768), (2048, 143360), (4096, 143360),
                                        (16384, 0), (16384, 143360), (2000, 300000)])
def test_single_sequence(new, prefix):
    q, kv, bt, cu, sl, mq, mk = _problem([(new, prefix)])
    out = _run(q, kv, bt, cu, sl, mq, mk)
    rows = None if new * (new + prefix) <= 2048 * 40000 else [[(0, 256), (new // 2, new // 2 + 128), (new - 256, new)]]
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, one, SCALE, rows=rows)
    _check(out, ref, cu, rows)


def test_ragged_batch():
    seqs = [(1000, 5000), (2048, 70001), (300, 0), (17, 40000), (2500, 1)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=1)
    out = _run(q, kv, bt, cu, sl, mq, mk)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, one, SCALE)
    _check(out, ref, cu)


@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_splits(splits):
    seqs = [(2048, 32768), (700, 9000)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=2)
    out = _run(q, kv, bt, cu, sl, mq, mk, splits=splits)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, one, SCALE)
    _check(out, ref, cu)


def test_descales():
    q, kv, bt, cu, sl, mq, mk = _problem([(1024, 5000)], seed=3)
    ds = (0.5, 2.0, 0.25)
    out = _run(q, kv, bt, cu, sl, mq, mk, descale=ds)
    d = [torch.tensor([x], device="cuda") for x in ds]
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, *d, SCALE)
    _check(out, ref, cu)


def test_far_pages():
    """Pages more than 4 GiB into the cache (64-bit page bases)."""
    off = (5 << 30) // (PAGE * 2 * D)
    q, kv, bt, cu, sl, mq, mk = _problem([(1024, 3000)], seed=4, page_offset=off)
    out = _run(q, kv, bt, cu, sl, mq, mk)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, one, SCALE)
    _check(out, ref, cu)


def test_deterministic_and_graph_replay():
    seqs = [(2048, 20000), (512, 3000)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=5)
    first = _run(q, kv, bt, cu, sl, mq, mk)
    second = _run(q, kv, bt, cu, sl, mq, mk)
    assert torch.equal(first, second)
    for splits in (1, 4):
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
        one = torch.ones(1, device="cuda")
        ws = torch.empty(8 << 20, dtype=torch.float32, device="cuda")
        fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, one, one, one, SCALE, splits=splits, workspace=ws)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, one, one, one, SCALE, splits=splits, workspace=ws)
        q2, kv2, _, _, _, _, _ = _problem(seqs, seed=6)
        q.copy_(q2)
        live = kv != 0x7F
        kv[live] = kv2[live] & 0xF7  # new finite codes where the old ones were live
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        eager = _run(q, kv, bt, cu, sl, mq, mk, splits=splits)
        assert torch.equal(out, eager)
        ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, one, SCALE)
        _check(out, ref, cu)
