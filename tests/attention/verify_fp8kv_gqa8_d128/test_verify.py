# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``verify_fp8kv`` against the contract in ``verify_fp8kv_gqa8_d128/reference.py``.

Served shapes: Ergo's global layers at TP8 (8 query heads, 1 KV head, head dim 128) and TEP4 (2 KV heads),
1 to 64 requests or up to 256 at TP8 in groups of at most 64 with 5, 7 or 9 query positions per request,
ragged contexts and CUDA-graph padding requests (seq_len 0).
The batches carry e4m3 NaN bytes in every slot past a sequence end and garbage block-table entries past a request's
last page. Every case: each request against the fp64 reference, three launches bit for bit equal, a CUDA graph
replayed into NaN-filled outputs; small grids exercise the page-table refills (more than 64 chunks per wave), large
ones the equal-range kernel's empty ranges.
"""

import functools

import flydsl.compiler as flyc
import pytest
import torch

from amd_kernels import routes
from amd_kernels.attention import verify_fp8kv, verify_fp8kv_blocker
from amd_kernels.attention.verify_fp8kv_gqa8_d128 import MAX_REQS, host
from amd_kernels.attention.verify_fp8kv_gqa8_d128.reference import HG, D, check_close, verify_reference

K_SCALE, V_SCALE = 0.75, 1.25
SM_SCALE = D**-0.5
# host constants that, raised out of reach, send every call to the equal-range kernel
ONE_REQUEST_THRESHOLDS = (
    "FOUR_WAVE_MIN_CUS", "LONG_BLOCK_FOUR_WAVE_MIN_CUS", "SINGLE_WAVE_MIN_CUS", "FOUR_WAVE_MIN_KV_HEADS",
)

# (id, requests, query positions, page, padding requests, context upper bound, grid (None: the host's), KV heads)
CASES = [
    (f"q{ql}_r{r}", r, ql, 32, 0, 9000, None) for ql in (7, 9) for r in (1, 2, 5, 8, 16, 17, 32)
] + [
    ("q7_r3_pad2", 3, 7, 32, 2, 9000, None),
    ("q9_r6_pad3", 6, 9, 32, 3, 9000, None),
    ("q9_r62_pad2", 62, 9, 32, 2, 3000, None),
    ("q7_r4_p128", 4, 7, 128, 1, 9000, None),
    ("q9_r2_grid3_long", 2, 9, 32, 0, 40000, 3),
    ("q7_r40_grid1000_short", 40, 7, 32, 0, 200, 1000),
    ("q9_r40_grid1000_short", 40, 9, 32, 0, 200, 1000),
    ("q7_r3_grid1000", 3, 7, 32, 1, 9000, 1000),
    ("q1_r8", 8, 1, 32, 0, 9000, None),
    ("q4_r8", 8, 4, 32, 1, 9000, None),
    ("q7_r62_pad2", 62, 7, 32, 2, 3000, None),
    ("q8_r24", 24, 8, 32, 1, 9000, None),
    ("q2_r40", 40, 2, 32, 0, 3000, None),
    ("q3_r24", 24, 3, 32, 1, 9000, None),
    ("q5_r24_pad1", 24, 5, 32, 1, 9000, None),
    ("q6_r4", 4, 6, 32, 0, 9000, None),
    ("q10_r2", 2, 10, 32, 0, 9000, None),
    ("q5_r65", 65, 5, 32, 0, 300, None),
    ("q7_r80", 80, 7, 32, 0, 300, None),
    ("q9_r96", 96, 9, 32, 0, 300, None),
    ("q7_r128", 128, 7, 32, 0, 300, None),
    ("q9_r129", 129, 9, 128, 0, 300, None),
    ("q5_r193", 193, 5, 32, 0, 300, None),
    ("q9_r256", 256, 9, 32, 0, 300, None),
]
CASES = [c + (1,) for c in CASES] + [
    (f"q{ql}_r{r}_hkv2", r, ql, 32, pad, ctx_hi, None, 2)
    for ql, r, pad, ctx_hi in (
        (7, 2, 1, 9000), (7, 12, 0, 9000), (7, 24, 0, 3000), (7, 48, 0, 2000), (9, 12, 0, 9000), (9, 62, 2, 2000)
    )
]


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def make_batch(reqs, ql, page, pad, ctx_hi, gen, hkv=1):
    """Distinct pages per request; ``pad`` padding requests (seq 0) appended; NaN bytes past every sequence end."""
    ctx = torch.randint(0, ctx_hi, (reqs,), generator=gen)
    ctx[0] = ctx_hi + 1000
    seq = ctx + ql
    nblk = int((seq.max() + page - 1) // page) + 2
    n_pages = int(sum((s + page - 1) // page for s in seq)) + 8
    pool = (torch.randn((n_pages, hkv, page, 2 * D), generator=gen) * 1.2).to(torch.float8_e4m3fn).view(torch.uint8)
    perm = torch.randperm(n_pages, generator=gen)
    bt = torch.randint(-(2**20), 2**20, (reqs + pad, nblk), generator=gen, dtype=torch.int32)
    used = 0
    for r in range(reqs):
        nb = int((seq[r] + page - 1) // page)
        bt[r, :nb] = perm[used : used + nb].int()
        used += nb
        pool[int(bt[r, nb - 1]), :, int(seq[r]) - (nb - 1) * page :] = 0x7F  # e4m3 NaN
    seq_lens = torch.cat([seq, torch.zeros(pad, dtype=seq.dtype)]).int()
    q = (torch.randn(((reqs + pad) * ql, HG * hkv, D), generator=gen) * 1.5).bfloat16()
    return [t.cuda() for t in (pool, bt, seq_lens, q)]


@functools.cache
def scales():
    return torch.tensor(K_SCALE, device="cuda"), torch.tensor(V_SCALE, device="cuda")


def launch(batch, ql, out, grid=None):
    pool, bt, seq_lens, q = batch
    ks, vs = scales()
    if grid is None:
        verify_fp8kv(q, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, out)
    else:
        host.verify_fp8kv(q, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, out, grid=grid)


def same_bits(a, b):
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def record_kernels(monkeypatch):
    """The kernels the host runs: 4 / 1 (one-request kernel, waves) or "ranges" (equal-range kernel)."""
    ran = []
    get_kernel, verify_ranges = host._get_kernel, host._verify_ranges
    monkeypatch.setattr(host, "_get_kernel", lambda *a: ran.append(a[2]) or get_kernel(*a))
    monkeypatch.setattr(host, "_verify_ranges", lambda *a: ran.append("ranges") or verify_ranges(*a))
    return ran


@pytest.mark.parametrize("name,reqs,ql,page,pad,ctx_hi,grid,hkv", CASES, ids=[c[0] for c in CASES])
@torch.inference_mode()
def test_verify(name, reqs, ql, page, pad, ctx_hi, grid, hkv, monkeypatch):
    require_gfx950()
    ran = record_kernels(monkeypatch)
    check_case(name, reqs, ql, page, pad, ctx_hi, grid, hkv)
    if hkv >= host.FOUR_WAVE_MIN_KV_HEADS and reqs + pad <= host._cu_count(torch.device("cuda")):
        assert set(ran) == {4}, f"{name}: expected the 4-wave kernel, ran {ran}"


@pytest.mark.parametrize("reqs,ql", [(4, 7), (8, 9), (15, 7), (16, 7), (8, 1), (8, 4), (40, 1)])
@torch.inference_mode()
def test_equal_range_kernel_forced(reqs, ql, monkeypatch):
    """The equal-range kernel and both its combines at request counts the one-request kernel serves on this GPU
    (GPUs with fewer CUs per request run them)."""
    require_gfx950()
    for name in ONE_REQUEST_THRESHOLDS:
        monkeypatch.setattr(host, name, 1 << 20)
    check_case(f"ranges_q{ql}_r{reqs}", reqs, ql, 32, 1, 9000, None)


def check_case(name, reqs, ql, page, pad, ctx_hi, grid, hkv=1):
    gen = torch.Generator().manual_seed(reqs * 31 + ql)
    batch = make_batch(reqs, ql, page, pad, ctx_hi, gen, hkv)
    pool, bt, seq_lens, q = batch
    ks, vs = scales()
    out = torch.full_like(q, float("nan"))
    assert verify_fp8kv_blocker(q, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, out) is None
    launch(batch, ql, out, grid)
    torch.cuda.synchronize()
    ref = verify_reference(q, pool, bt, seq_lens, ql, SM_SCALE, K_SCALE, V_SCALE)
    worst = (1.0, 0.0)
    for r in range(reqs):
        sl = slice(r * ql, (r + 1) * ql)
        cos, rel = check_close(out[sl], ref[sl], f"{name} request {r}")
        worst = (min(worst[0], cos), max(worst[1], rel))
    assert torch.isnan(out[reqs * ql :].float()).all(), "padding rows must stay untouched"
    print(f"{name}: worst cosine {worst[0]:.7f}, worst rel L2 {worst[1]:.2e}")
    for _ in range(2):
        again = torch.full_like(q, float("nan"))
        launch(batch, ql, again, grid)
        torch.cuda.synchronize()
        assert same_bits(again, out), f"{name}: run-to-run bits differ"
    graph_out = torch.full_like(q, float("nan"))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch(batch, ql, graph_out, grid)
    graph_out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert same_bits(graph_out, out), f"{name}: graph replay differs"


@pytest.mark.parametrize("order", [[0, 3, 1, 2], [3]], ids=["inside_batch", "alone"])
@torch.inference_mode()
def test_padding_request(order):
    """A padding request (seq_len 0) between live ones, or as the only request: the live requests stay correct, its
    rows untouched."""
    require_gfx950()
    ql = 7
    pool, bt, seq_lens, q = make_batch(3, ql, 32, 1, 9000, torch.Generator().manual_seed(5))
    n = len(order)
    order = torch.tensor(order, device=seq_lens.device)
    bt, seq_lens = bt[order].contiguous(), seq_lens[order].contiguous()
    q = q.view(4, ql, HG, D)[order].reshape(n * ql, HG, D).contiguous()
    ks, vs = scales()
    out = torch.full_like(q, float("nan"))
    verify_fp8kv(q, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, out)
    torch.cuda.synchronize()
    ref = verify_reference(q, pool, bt, seq_lens, ql, SM_SCALE, K_SCALE, V_SCALE)
    for r, src in enumerate(order.tolist()):
        rows = slice(r * ql, (r + 1) * ql)
        if src == 3:
            assert torch.isnan(out[rows].float()).all(), "padding rows must stay untouched"
        else:
            check_close(out[rows], ref[rows], f"request {r}")


@pytest.mark.parametrize(
    "reqs,ql,kernel",
    [(2, 7, 4), (7, 9, 4), (8, 9, "ranges"), (40, 7, 1)],
    ids=["one_request_r2", "one_request_r7", "ranges_r8_forced", "single_wave_r40"],
)
@torch.inference_mode()
def test_strided_q(reqs, ql, kernel, monkeypatch):
    """q as a view into a fused qkv output (row stride 1280 = q 1024 + k 128 + v 128): the same bits as contiguous q,
    on both kernels and both one-request modes (each case checks which one it ran)."""
    require_gfx950()
    if kernel == "ranges":
        for name in ONE_REQUEST_THRESHOLDS:
            monkeypatch.setattr(host, name, 1 << 20)
    ran = record_kernels(monkeypatch)
    pool, bt, seq_lens, q = make_batch(reqs, ql, 32, 1, 9000, torch.Generator().manual_seed(11 + reqs))
    rows = q.shape[0]
    qkv = torch.randn((rows, HG * D + 2 * D), device=q.device).bfloat16()
    qkv[:, : HG * D] = q.view(rows, HG * D)
    qs = qkv[:, : HG * D].view(rows, HG, D)
    assert not qs.is_contiguous() and torch.equal(qs, q)
    ks, vs = scales()
    assert verify_fp8kv_blocker(qs, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, torch.empty_like(q)) is None
    ref, out = torch.full_like(q, float("nan")), torch.full_like(q, float("nan"))
    verify_fp8kv(q, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, ref)
    verify_fp8kv(qs, pool, bt, seq_lens, ql, SM_SCALE, ks, vs, out)
    torch.cuda.synchronize()
    assert not torch.isnan(ref[: reqs * ql].float()).any(), "the contiguous call wrote nothing"
    assert same_bits(out, ref), "strided q changed the output"
    assert set(ran) == {kernel}, f"expected the {kernel} kernel, ran {ran}"


@pytest.mark.parametrize("cus", [32, 64, 128, 256])
def test_dispatch_every_request_count(cus, monkeypatch):
    """Host only (launches stubbed): on a GPU with `cus` CUs, every KV-head count, query length and request count
    dispatches to a kernel whose grid covers the requests."""

    class Part:
        def __init__(self, n):
            self.n = n

        def numel(self):
            return self.n

        def data_ptr(self):
            return 0

    ran = []
    monkeypatch.setattr(host, "_cu_count", lambda dev: cus)
    monkeypatch.setattr(host, "_part_buffer", lambda dev, n: Part(n))
    monkeypatch.setattr(host, "_run_compiled", lambda *a: None)
    monkeypatch.setattr(host, "_get_kernel", lambda ql, bs, waves: ran.append(waves))
    monkeypatch.setattr(host, "_get_combine", lambda *a: None)
    monkeypatch.setattr(host, "_verify_ranges", lambda *a: ran.append("ranges"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    for hkv in (1, 2, 4, 8):
        kv = torch.empty((1, hkv, 32, 2 * D), dtype=torch.uint8)
        for ql in range(1, 11):
            for reqs in range(1, MAX_REQS + 1):
                q = torch.empty((reqs * ql, HG * hkv, D), dtype=torch.bfloat16)
                seq = torch.zeros(reqs, dtype=torch.int32)
                ran.clear()
                host.verify_fp8kv(q, kv, torch.zeros((reqs, 1), dtype=torch.int32), seq, ql, SM_SCALE, seq, seq,
                                  torch.empty_like(q))
                assert len(ran) == 1, (cus, hkv, ql, reqs, ran)


def test_grouped_blocker(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: True)
    scale = torch.tensor(1.0)
    for reqs, hkv, lengths in (
        (64, 2, range(1, 11)), (65, 1, (5, 7, 9)), (65, 2, ()), (256, 1, (5, 7, 9)), (257, 1, ()),
    ):
        pool = torch.empty((1, hkv, 32, 2 * D), dtype=torch.uint8)
        bt = torch.zeros((reqs, 1), dtype=torch.int32)
        seq = torch.zeros(reqs, dtype=torch.int32)
        for ql in range(1, 11):
            q = torch.empty((reqs * ql, hkv * HG, D), dtype=torch.bfloat16)
            reason = verify_fp8kv_blocker(q, pool, bt, seq, ql, SM_SCALE, scale, scale, torch.empty_like(q))
            assert (reason is None) == (ql in lengths), (reqs, hkv, ql, reason)


def test_grouped_block_table(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: True)
    q = torch.empty((65 * 7, HG, D), dtype=torch.bfloat16)
    kv = torch.empty((1, 1, 32, 2 * D), dtype=torch.uint8)
    bt = torch.zeros((65, 3), dtype=torch.int32)
    seq = torch.zeros(65, dtype=torch.int32)
    scale = torch.tensor(1.0)
    for table, lens in ((bt[:-1], seq), (bt[:, :0], seq), (bt[:, 0], seq), (bt, bt[:, :1])):
        assert verify_fp8kv_blocker(q, kv, table, lens, 7, SM_SCALE, scale, scale, torch.empty_like(q)) is not None


@pytest.mark.parametrize("ql", [7, 9])
@torch.inference_mode()
def test_grouped_graph_replay(ql):
    """Replay strided Q with fresh data and entire groups switching between live and padding."""
    require_gfx950()
    n = 193
    pool, bt, seq, q = make_batch(n, ql, 32, 0, 300, torch.Generator().manual_seed(42))
    qs = torch.empty((n * ql, HG + 2, D), device=q.device, dtype=q.dtype)[:, :HG]
    qs.copy_(q)
    out = torch.full_like(q, float("nan"))
    ks, vs = scales()
    assert verify_fp8kv_blocker(qs, pool, bt, seq, ql, SM_SCALE, ks, vs, out) is None
    batch = [pool, bt, seq, qs]
    launch(batch, ql, out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        launch(batch, ql, out)

    live = seq.clone()
    for lo, hi in ((48, 96), (144, n), (0, n), (0, 0)):
        seq.copy_(live)
        seq[lo:hi].zero_()
        qs.normal_()
        expected = torch.full_like(q, float("nan"))
        launch([pool, bt, seq, qs.contiguous()], ql, expected)
        out.fill_(float("nan"))
        g.replay()
        assert same_bits(out, expected)
        assert torch.isnan(out[lo * ql:hi * ql]).all()
        assert torch.isfinite(out[:lo * ql]).all() and torch.isfinite(out[hi * ql:]).all()


@torch.inference_mode()
def test_q_layouts_refused():
    """Rows that overlap (a row stride below the packed row, or 0 from expand) or are not 16-byte aligned are refused."""
    require_gfx950()
    pool, bt, seq_lens, q = make_batch(2, 7, 32, 0, 9000, torch.Generator().manual_seed(3))
    rows = q.shape[0]
    ks, vs = scales()
    flat = torch.zeros(rows * (HG * D + 4) + HG * D, device=q.device, dtype=torch.bfloat16)
    for bad in (
        q[:1].expand(rows, HG, D),
        flat.as_strided((rows, HG, D), (512, D, 1)),
        flat.as_strided((rows, HG, D), (HG * D + 4, D, 1)),
        flat.as_strided((rows, HG, D), (HG * D, D, 1), 4),
    ):
        assert verify_fp8kv_blocker(bad, pool, bt, seq_lens, 7, SM_SCALE, ks, vs, torch.empty_like(q)) is not None, \
            bad.stride()


@torch.inference_mode()
def test_warmup_no_compile_after(monkeypatch):
    """No new compilations after the single-group tiers and the first grouped batch."""
    require_gfx950()
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", type(fn).__name__))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting)
    gen = torch.Generator().manual_seed(7)
    for ql in (5, 7, 9):
        full = make_batch(256, ql, 32, 0, 128, gen)
        pool, bt, seq_lens, q = full
        out = torch.empty_like(q)
        for reqs in (1, 2, 4, 8, 16, 32, 64, 65):
            launch([pool, bt[:reqs], seq_lens[:reqs], q[: reqs * ql]], ql, out[: reqs * ql])
        torch.cuda.synchronize()
        before = len(compiled)
        for reqs in (3, 5, 12, 17, 24, 31, 33, 48, 63, 80, 96, 127, 128, 129, 192, 193, 255, 256):
            launch([pool, bt[:reqs], seq_lens[:reqs], q[: reqs * ql]], ql, out[: reqs * ql])
        torch.cuda.synchronize()
        assert len(compiled) == before, compiled[before:]


@pytest.mark.parametrize("reqs", [9, 16, 17])
@torch.inference_mode()
def test_ranges_stage_count_keeps_bits(reqs, monkeypatch):
    """The LDS stage count of the equal-range kernel (3 up to 16 requests, 4 above) does not change a bit of the output."""
    require_gfx950()
    ql = 9
    batch = make_batch(reqs, ql, 32, 0, 40000, torch.Generator().manual_seed(reqs))
    out = torch.empty_like(batch[3])
    launch(batch, ql, out)
    torch.cuda.synchronize()
    real_get = host._get_kernel_ranges
    for stages in (2, 3, 4):
        calls = 0

        def get_kernel_ranges(ql_, bs, _st, stages=stages):
            nonlocal calls
            calls += 1
            return real_get(ql_, bs, stages)

        monkeypatch.setattr(host, "_get_kernel_ranges", get_kernel_ranges)
        other = torch.empty_like(out)
        launch(batch, ql, other)
        torch.cuda.synchronize()
        assert calls >= 1, f"{reqs} requests: {stages} stages did not call _get_kernel_ranges"
        assert same_bits(other, out), f"{reqs} requests: {stages} stages differ"
