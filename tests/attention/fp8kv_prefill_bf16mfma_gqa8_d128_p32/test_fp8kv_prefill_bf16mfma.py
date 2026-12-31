# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Paged FP8-KV prefill with bf16 queries against its fp64 reference: served chunk sizes over long prefixes, ragged
batches, every split count, descales, far pages (> 4 GiB into the cache), NaN bytes in unused page rows, graph replay,
determinism."""

import pytest
import torch

from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import fp8kv_prefill, fp8kv_prefill_reference
from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32.reference import COS_MIN, REL_L2_TOL

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName,
    reason="gfx950 only",
)

H, D, PAGE = 8, 128, 32
SCALE = D**-0.5
FP8 = torch.float8_e4m3fn


def _problem(seqs, seed=0, extra_pages=16, nan_fill=True, page_offset=0, q_scale=1.5):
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
            kv[perm[i + np_ - 1], 0, L - (np_ - 1) * PAGE:] = 0x7F
            bt[b, np_:] = int(perm[i + np_ - 1])
        i += np_
    cu = torch.tensor([0] + list(torch.tensor([n for n, _ in seqs]).cumsum(0).tolist()), dtype=torch.int32,
                      device="cuda")
    T = int(cu[-1])
    q = (torch.randn(T, H, D, device="cuda", generator=g) * q_scale).to(torch.bfloat16)
    sl = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return q, kv, bt, cu, sl, max(n for n, _ in seqs), max(lens)


def _check(out, ref, cu, rows=None):
    for b in range(len(cu) - 1):
        spans = [(0, int(cu[b + 1] - cu[b]))] if rows is None else rows[b]
        for a, e in spans:
            o = out[int(cu[b]) + a:int(cu[b]) + e].double()
            r = ref[int(cu[b]) + a:int(cu[b]) + e].double()
            assert torch.isfinite(o).all()
            cos = torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item()
            rel = ((o - r).norm() / r.norm()).item()
            assert cos >= COS_MIN and rel <= REL_L2_TOL, (b, a, e, cos, rel)


def _run(q, kv, bt, cu, sl, mq, mk, splits=None, descale=(1.0, 1.0)):
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    d = [torch.tensor([x], dtype=torch.float32, device="cuda") for x in descale]
    fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, *d, SCALE, splits=splits)
    return out


def _rows(new, prefix):
    return None if new * (new + prefix) <= 2048 * 40000 else [[(0, 256), (new // 2, new // 2 + 128), (new - 256, new)]]


@pytest.mark.parametrize("new,prefix", [(512, 0), (2048, 0), (2048, 32768), (2048, 143360), (2048, 307200),
                                        (4096, 143360), (8192, 143360), (16384, 0), (16384, 32768),
                                        (16384, 143360), (16384, 307200), (2000, 300000)])
def test_single_sequence(new, prefix):
    q, kv, bt, cu, sl, mq, mk = _problem([(new, prefix)])
    out = _run(q, kv, bt, cu, sl, mq, mk)
    rows = _rows(new, prefix)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE, rows=rows)
    _check(out, ref, cu, rows)


def test_ragged_batch():
    seqs = [(1000, 5000), (2048, 70001), (300, 0), (17, 40000), (2500, 1), (1, 9000), (64, 63)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=1)
    out = _run(q, kv, bt, cu, sl, mq, mk)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE)
    _check(out, ref, cu)


@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
def test_splits(splits):
    seqs = [(2048, 32768), (700, 9000)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=2)
    out = _run(q, kv, bt, cu, sl, mq, mk, splits=splits)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE)
    _check(out, ref, cu)


def test_descales():
    q, kv, bt, cu, sl, mq, mk = _problem([(1024, 5000)], seed=3)
    ds = (2.0, 0.25)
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
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE)
    _check(out, ref, cu)


def test_deterministic_and_graph_replay():
    seqs = [(2048, 20000), (512, 3000)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=5)
    first = _run(q, kv, bt, cu, sl, mq, mk)
    second = _run(q, kv, bt, cu, sl, mq, mk)
    assert torch.equal(first, second)
    one = torch.ones(1, device="cuda")
    for splits in (1, 4):
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
        ws = torch.empty(8 << 20, dtype=torch.float32, device="cuda")
        fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, one, one, SCALE, splits=splits, workspace=ws)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, one, one, SCALE, splits=splits, workspace=ws)
        q2, kv2, _, _, _, _, _ = _problem(seqs, seed=6)
        q.copy_(q2)
        live = kv != 0x7F
        kv[live] = kv2[live] & 0xF7
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        eager = _run(q, kv, bt, cu, sl, mq, mk, splits=splits)
        assert torch.equal(out, eager)
        ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE)
        _check(out, ref, cu)


def _new_kv(cu, seed, strided=False):
    """The new tokens' bf16 K/V [T, 1, 128] (strided: column slices of a packed [T, 1280] qkv-like buffer)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = int(cu[-1])
    buf = torch.randn(T, 1280 if strided else 2 * D, device="cuda", generator=g).to(torch.bfloat16)
    k0 = 1024 if strided else 0
    return buf[:, k0:k0 + D].unsqueeze(1), buf[:, k0 + D:k0 + 2 * D].unsqueeze(1)


def _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn, splits=None, descale=(1.0, 1.0), out=None, v_image=None):
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda") if out is None else out
    d = [torch.tensor([x], dtype=torch.float32, device="cuda") for x in descale]
    fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, *d, SCALE, k_new=kn, v_new=vn, splits=splits,
                  v_image=v_image)
    return out


@pytest.mark.parametrize("new,prefix", [(64, 0), (2048, 0), (2048, 32768), (2048, 143360), (4096, 143360),
                                        (8192, 143360), (16384, 0), (16384, 32768)])
def test_new_kv_single_sequence(new, prefix):
    """bf16 new K/V: the new tokens attend to them, the prefix comes from the cache (the cache's new-token rows hold
    unrelated e4m3 values that must not be read)."""
    q, kv, bt, cu, sl, mq, mk = _problem([(new, prefix)], seed=10)
    kn, vn = _new_kv(cu, 11)
    out = _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn)
    rows = _rows(new, prefix)
    one = torch.ones(1, device="cuda")
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE, rows=rows, k_new=kn, v_new=vn)
    _check(out, ref, cu, rows)


@pytest.mark.parametrize("splits", [1, 2, 4, 8, 16])
def test_new_kv_ragged_splits_strided(splits):
    seqs = [(1000, 5000), (2048, 70001), (300, 0), (17, 40000), (2500, 1), (1, 9000), (64, 63), (65, 64), (100, 0), (5, 0)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=12)
    kn, vn = _new_kv(cu, 13, strided=True)
    ds = (1.9, 0.45)
    out = _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn, splits=splits, descale=ds)
    d = [torch.tensor([x], device="cuda") for x in ds]
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, *d, SCALE, k_new=kn, v_new=vn)
    _check(out, ref, cu)


def test_new_kv_graph_replay():
    seqs = [(2048, 20000), (512, 3000), (100, 0)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=14)
    kn, vn = _new_kv(cu, 15, strided=True)
    one = torch.ones(1, device="cuda")
    for splits in (1, 4):
        out = torch.zeros(q.shape, dtype=torch.bfloat16, device="cuda")
        vimg = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn, splits=splits, out=out, v_image=vimg)
        first = out.clone()
        assert torch.equal(first, _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn, splits=splits))
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, one, one, SCALE, k_new=kn, v_new=vn, splits=splits,
                          v_image=vimg)
        q2, kv2, _, _, _, _, _ = _problem(seqs, seed=16)
        kn2, vn2 = _new_kv(cu, 17)
        q.copy_(q2)
        kn.copy_(kn2)
        vn.copy_(vn2)
        live = kv != 0x7F
        kv[live] = kv2[live] & 0xF7
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn, splits=splits))
        ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, one, one, SCALE, k_new=kn, v_new=vn)
        _check(out, ref, cu)


def _host_lens(seqs):
    return [n for n, _ in seqs], [n + p for n, p in seqs]


# Batches mixing short and long new-token counts and prefixes, a cold sequence, a tiny-T long-P sequence, and many
# small similar sequences.
SEQ_LENS_HOST_CASES = [
    [(2048, 60000), (300, 120000)],
    [(1500, 50000), (200, 9000), (700, 200000), (64, 0)],
    [(180, 100000), (2373, 4000), (1000, 6000)],
    [(5, 70000), (2000, 300)],
    [(100, 0), (300, 0)],
    [(128, 5000)] * 12,
]


def test_seq_lens_host_matches_single_sequence_calls():
    """With host lengths, each sequence's rows equal a call with that sequence alone at its planned split count bit for
    bit when the package plans one launch per sequence, and the batched call's otherwise."""
    from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import plan_launches

    per_sequence = 0
    for k, seqs in enumerate(SEQ_LENS_HOST_CASES):
        q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=20 + k)
        kn, vn = _new_kv(cu, 40 + k, strided=True)
        out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
        one = torch.ones(1, device="cuda")
        fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, one, one, SCALE, k_new=kn, v_new=vn,
                      seq_lens_host=_host_lens(seqs))
        plan = plan_launches(*_host_lens(seqs), torch.cuda.get_device_properties(q.device).multi_processor_count)
        if plan is None:
            assert torch.equal(out, _run_new(q, kv, bt, cu, sl, mq, mk, kn, vn)), k
            continue
        per_sequence += 1
        for i, (n, p) in enumerate(seqs):
            a, b = int(cu[i]), int(cu[i + 1])
            cu1 = torch.tensor([0, n], dtype=torch.int32, device="cuda")
            alone = _run_new(q[a:b], kv, bt[i:i + 1], cu1, sl[i:i + 1], n, n + p, kn[a:b], vn[a:b], splits=plan[i])
            assert torch.equal(out[a:b], alone), (k, i)
    assert per_sequence >= 3  # non-vacuity: most cases take the per-sequence launches


def test_seq_lens_host_reference():
    seqs = [(1024, 30000), (200, 60000), (64, 0), (700, 3000)]
    q, kv, bt, cu, sl, mq, mk = _problem(seqs, seed=30)
    kn, vn = _new_kv(cu, 31)
    ds = (1.7, 0.6)
    d = [torch.tensor([x], device="cuda") for x in ds]
    out = torch.empty(q.shape, dtype=torch.bfloat16, device="cuda")
    fp8kv_prefill(q, kv, bt, cu, sl, mq, mk, out, None, *d, SCALE, k_new=kn, v_new=vn, seq_lens_host=_host_lens(seqs))
    ref = fp8kv_prefill_reference(q, kv, bt, cu, sl, *d, SCALE, k_new=kn, v_new=vn)
    _check(out, ref, cu)
