# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""swa_draft_block_bf16kv at 16 query / 2 KV heads against its reference (contract), the one-KV-head build's bits per
KV head, determinism, CUDA graph replay, no compile after warm-up, and vLLM's Triton unified attention (the served
path) when vLLM is importable."""

import flydsl.compiler as flyc
import pytest
import torch

from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import (
    check_close,
    decode_reference,
    host,
    swa_draft_block_bf16kv,
    warmup_swa_draft_block_bf16kv,
)

W, PAGE, SCALE = 32768, 64, 128**-0.5
LAYOUTS = ("block", "head", "gap", "layers")


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def make_batch(seqs, ql, seed=0, page=PAGE, layout="block", grow=0):
    """Requests with the given sequence lengths (below ``ql``: a graph padding request), pages shuffled over a pool.
    ``layout``: KV heads inside a block (``block``), a plane per head (``head``), bytes after a block's heads (``gap``)
    or after each head (``layers``)."""
    dev = torch.device("cuda")
    gen = torch.Generator(dev).manual_seed(seed)
    n = len(seqs)
    first = [max(0, s - ql - W + 1) // page for s in seqs]
    count = [max(0, (s + grow + page - 1) // page - f) for s, f in zip(seqs, first)]
    pages = sum(count) + 1
    bt = torch.zeros(n, max(1, max(f + c for f, c in zip(first, count))), dtype=torch.int32)
    pool = torch.randperm(pages - 1, generator=torch.Generator().manual_seed(seed)).to(torch.int32) + 1
    at = 0
    for r in range(n):
        bt[r, first[r]:first[r] + count[r]] = pool[at:at + count[r]]
        at += count[r]
    shape = {"block": (pages, 2, page, 256), "head": (2, pages, page, 256), "gap": (pages, 3, page, 256),
             "layers": (pages, 2, 3 * page, 256)}[layout]
    kv = torch.randn(shape, generator=gen, device=dev, dtype=torch.float32).mul_(2).to(torch.bfloat16)
    kv = {"block": kv, "head": kv.transpose(0, 1), "gap": kv[:, :2], "layers": kv[:, :, :page]}[layout]
    q = torch.randn(n * ql, 16, 128, generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
    return q, kv, bt.to(dev), torch.tensor(seqs, dtype=torch.int32, device=dev)


def run(q, kv, bt, sl, ql, causal=True, **path):
    out = torch.zeros_like(q)
    swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, causal, out, **path)
    return out


def check(q, kv, bt, sl, ql, causal=True, **path):
    out = run(q, kv, bt, sl, ql, causal, **path)
    check_close(out, decode_reference(q, kv, bt, sl, ql, SCALE, W, causal), ql)
    for r, s in enumerate(sl.tolist()):  # padding requests write nothing
        if s < ql:
            assert (out[r * ql:(r + 1) * ql] == 0).all()
    return out


CASES = [
    # (ql, sequence lengths)
    (6, [150000]),
    (6, [150000, 113000, 0, 299999]),  # a padding request in the batch
    (8, [140000, 40, 32770, 32769, 65536, 7]),  # short contexts, window edges, seq < ql
    (6, [150000 + 37 * i for i in range(16)]),
    (8, [150000 + 37 * i for i in range(32)]),
    (7, [33000, 5000, 70000]),
    (8, [150000, 151000]),
    (8, [150000 + 37 * i for i in range(5)]),
    (8, [150000 + 37 * i for i in range(12)]),
    (1, [150000, 9, 1]),
]


@pytest.mark.parametrize("ql,seqs", CASES)
@torch.inference_mode()
def test_contract(ql, seqs):
    require_gfx950()
    check(*make_batch(seqs, ql), ql)


@pytest.mark.parametrize("ql", range(1, 9))
@pytest.mark.parametrize("path", [{"merge": True}, {"splits": 1}, {"splits": 2}, {"splits": 4}], ids=str)
@torch.inference_mode()
def test_query_lengths(ql, path):
    require_gfx950()
    q, kv, bt, sl = make_batch([70000, W + ql, ql, 2 * ql - 1, 0], ql, seed=ql)
    sharpen_edges(kv, bt, sl, ql)
    check(q, kv, bt, sl, ql, **path)


@pytest.mark.parametrize("ql", [6, 8])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8, 9, 10, 16, 17, 24, 32, 33, 42, 43, 64, 65, 128, 129, 160, 256])
@torch.inference_mode()
def test_served_request_counts(ql, n):
    """Every launch plan up to ``MAX_REQS``, with a padding request and short contexts."""
    require_gfx950()
    seqs = [(40000, 150000, 33000, 70001)[i % 4] + 13 * i for i in range(n)]
    if n >= 3:
        seqs[1], seqs[-1] = ql - 1, 3 * ql
    check(*make_batch(seqs, ql, seed=n, page=32), ql)


def sharpen_edges(kv, bt, sl, ql, gain=4.0):
    """Scale K of the keys at each request's window start and query block, so that they carry the scores."""
    page = kv.shape[2]
    for r, s in enumerate(sl.tolist()):
        ctx = s - ql
        keys = [k for k in (*range(ctx - W - 2, ctx - W + ql + 2), *range(ctx - 2, s)) if 0 <= k < s]
        if s < ql or not keys:
            continue
        keys = torch.tensor(sorted(set(keys)), device=kv.device)
        pages = bt[r][keys // page].long()
        for h in range(2):
            kv[pages, h, keys % page, :128] *= gain


def differs(out, ref, ql):
    try:
        check_close(out, ref, ql)
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("page", [32, 64, 96])
@pytest.mark.parametrize("path", [{"merge": True}, {"splits": 1}, {"splits": 2}, {"splits": 3}, {"splits": 8},
                                  {"splits": 32}], ids=str)
@torch.inference_mode()
def test_window_edges_and_page_boundaries(page, path):
    """Contexts around the window length and around page ends, the keys at the edges carrying the scores."""
    require_gfx950()
    ql = 8
    seqs = [W + ql - 1, W + ql, W + ql + 1, W, W - 1, W + 1, 2 * W, 2 * W + ql, W + page, W + page + ql - 1,
            page, page + 1, page - 1, page + ql, ql, ql + 1, 3 * page + 3, 5 * page]
    q, kv, bt, sl = make_batch(seqs, ql, seed=page, page=page)
    sharpen_edges(kv, bt, sl, ql)
    for causal in (True, False):
        out = check(q, kv, bt, sl, ql, causal, **path)
        assert differs(out, decode_reference(q, kv, bt, sl, ql, SCALE, W - 1, causal), ql)
        assert differs(out, decode_reference(q, kv, bt, sl, ql, SCALE, W + 1, causal), ql)
        assert differs(out, decode_reference(q, kv, bt, sl, ql, SCALE, W, not causal), ql)


@pytest.mark.parametrize("splits", [None, 1, 2, 8, 32])
@torch.inference_mode()
def test_splits_and_noncausal(splits):
    require_gfx950()
    q, kv, bt, sl = make_batch([120000, 31000, 64], 6, seed=3)
    for causal in (True, False):
        check(q, kv, bt, sl, 6, causal, splits=splits)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("n", [3, 12])
@torch.inference_mode()
def test_cache_layouts(layout, n):
    """The page stride and the KV-head stride are the cache's."""
    require_gfx950()
    seqs = [150000 + 37 * i for i in range(n)]
    q, kv, bt, sl = make_batch(seqs, 8, seed=2, layout=layout)
    out = check(q, kv, bt, sl, 8)
    dense = kv.contiguous()
    assert torch.equal(out, run(q, dense, bt, sl, 8))


def one_kv_head_problem(q, kv, bt, sl, ql):
    """The same attention as 2 n requests of one KV head: request ``2 r + h`` is KV head h of request r."""
    n = sl.shape[0]
    pages, _, page, _ = kv.shape
    q8 = q.view(n, ql, 2, 8, 128).permute(0, 2, 1, 3, 4).reshape(2 * n * ql, 8, 128).contiguous()
    bt8 = torch.stack((2 * bt, 2 * bt + 1), dim=1).reshape(2 * n, -1).contiguous()
    return q8, kv.reshape(2 * pages, 1, page, 256), bt8, sl.repeat_interleave(2).contiguous()


def from_one_kv_head(out8, n, ql):
    return out8.view(n, 2, ql, 8, 128).permute(0, 2, 1, 3, 4).reshape(n * ql, 16, 128)


@pytest.mark.parametrize("ql,seqs,splits", [
    (8, [150000], None),
    (6, [150000, 113000, 0, 299999], None),
    (8, [140000, 40, 32770, 7], None),
    (8, [150000 + 37 * i for i in range(3)], 32),
    (8, [150000 + 37 * i for i in range(16)], 8),
    (6, [140000, 40, 32770, 32769, 65536, 5], 4),
    (7, [33000, 5000, 70000], 3),
])
@torch.inference_mode()
def test_bits_of_the_one_kv_head_build(monkeypatch, ql, seqs, splits):
    """Each KV head's rows are the one-KV-head build's at the same launch plan, bit for bit."""
    require_gfx950()
    q, kv, bt, sl = make_batch(seqs, ql, seed=9)
    n = len(seqs)
    if splits is None:
        monkeypatch.setattr(host, "MERGE_COMBINE", host.merge_combine_cfg(2 * n))
        assert 2 * n <= host.MERGE_MAX_REQS
        out = run(q, kv, bt, sl, ql, merge=True)
    else:
        out = run(q, kv, bt, sl, ql, splits=splits)
    out8 = run(*one_kv_head_problem(q, kv, bt, sl, ql), ql, splits=splits)
    assert torch.equal(out, from_one_kv_head(out8, n, ql))


@pytest.mark.parametrize("seqs", [[150000], [150000 + 37 * i for i in range(6)], [150000 + 37 * i for i in range(16)]])
@torch.inference_mode()
def test_values_beyond_fp16(seqs):
    """V far beyond the fp16 range: the split partials must keep it (fp32)."""
    require_gfx950()
    q, kv, bt, sl = make_batch(seqs, 6, seed=11)
    kv[..., 128:] *= 3e4
    out = check(q, kv, bt, sl, 6)
    assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("n", [2, 3, 12, 40])
@pytest.mark.parametrize("ql", [6, 8])
@torch.inference_mode()
def test_deterministic_and_graph_replay(n, ql):
    require_gfx950()
    seqs = [150000 + 11 * i for i in range(n)]
    seqs[-1] = ql - 1  # a padding request: captured, then live on replay
    q, kv, bt, sl = make_batch(seqs, ql, seed=5, grow=3)
    a, b = run(q, kv, bt, sl, ql), run(q, kv, bt, sl, ql)
    assert torch.equal(a, b)
    out = torch.zeros_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, True, out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, True, out)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, a)
    q.copy_(torch.randn_like(q.float()).to(torch.bfloat16))
    sl.add_(3)  # new positions: the graph reads the lengths from device memory
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(q, kv, bt, sl, ql))
    check_close(out, decode_reference(q, kv, bt, sl, ql, SCALE, W, True), ql)


@pytest.mark.parametrize("ql", range(1, 9))
@pytest.mark.parametrize("n,path", [(32, {"merge": True}), (160, {"splits": 1}), (160, {"splits": 3}),
                                    (100, {"splits": 8})], ids=str)
@torch.inference_mode()
def test_deterministic_under_load(ql, n, path):
    """Every query length on every kernel with all CUs busy: runs agree bit for bit and with the reference."""
    require_gfx950()
    seqs = [(150000, 33000, 70001, W + ql)[i % 4] + 13 * i for i in range(n)]
    q, kv, bt, sl = make_batch(seqs, ql, seed=ql, page=32)
    out = check(q, kv, bt, sl, ql, **path)
    for _ in range(5):
        assert torch.equal(out, run(q, kv, bt, sl, ql, **path))


@pytest.mark.parametrize("n", [2, 12, 70])
@torch.inference_mode()
def test_graph_captured_on_padding_requests(n):
    """A graph captured with every length below the block (a caller's capture metadata) serves the step's lengths."""
    require_gfx950()
    ql = 8
    q, kv, bt, sl = make_batch([150000 + 11 * i for i in range(n)], ql, seed=6)
    live = sl.clone()
    sl.fill_(1)
    out = torch.zeros_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, True, out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, True, out)
    g.replay()
    torch.cuda.synchronize()
    assert (out == 0).all()
    sl.copy_(live)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(q, kv, bt, sl, ql))
    check_close(out, decode_reference(q, kv, bt, sl, ql, SCALE, W, True), ql)


@pytest.mark.parametrize("max_reqs", [4, 64, 256])
@torch.inference_mode()
def test_no_compile_after_warmup(monkeypatch, max_reqs):
    require_gfx950()
    warmup_swa_draft_block_bf16kv(torch.device("cuda"), ql=8, window=W, block_size=PAGE, max_reqs=max_reqs,
                                  kv_heads=2)
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", "?"))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting)
    for n in (n for n in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 256) if n <= max_reqs):
        q, kv, bt, sl = make_batch([5000] * n, 8, seed=n)
        run(q, kv, bt, sl, 8)
    assert not compiled, compiled


@pytest.mark.parametrize("ql,n", [(6, 1), (6, 8), (8, 4), (8, 16), (6, 32)])
@torch.inference_mode()
def test_matches_vllm_triton(ql, n):
    require_gfx950()
    tua = pytest.importorskip("vllm.v1.attention.ops.triton_unified_attention")
    seqs = [150000 + 101 * i for i in range(n)]
    q, kv, bt, sl = make_batch(seqs, ql, seed=7)
    out = run(q, kv, bt, sl, ql)
    ref = torch.empty_like(q)
    kc, vc = kv.transpose(1, 2).split(128, dim=-1)
    one = torch.ones(1, dtype=torch.float32, device=q.device).expand(n, 2)
    cu = torch.arange(n + 1, dtype=torch.int32, device=q.device) * ql
    tua.unified_attention(q=q, k=kc, v=vc, out=ref, cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sl,
                          max_seqlen_k=max(seqs), softmax_scale=SCALE, causal=True, window_size=(W - 1, 0),
                          block_table=bt, softcap=0, q_descale=None, k_descale=one, v_descale=one)
    for h in range(2):
        a, b = out[:, 8 * h:8 * h + 8].double().flatten(), ref[:, 8 * h:8 * h + 8].double().flatten()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0)
        assert float(cos) > 0.99999, (h, float(cos))


@pytest.mark.parametrize("scale", [0.05, 0.125])
@pytest.mark.parametrize("n", [3, 12])
@torch.inference_mode()
def test_score_scale_is_the_callers(scale, n):
    """A score scale other than 1 / sqrt(128)."""
    require_gfx950()
    q, kv, bt, sl = make_batch([150000 + 37 * i for i in range(n)], 8, seed=4)
    out = torch.zeros_like(q)
    swa_draft_block_bf16kv(q, kv, bt, sl, 8, scale, W, True, out)
    check_close(out, decode_reference(q, kv, bt, sl, 8, scale, W, True), 8)
    assert differs(out, decode_reference(q, kv, bt, sl, 8, SCALE, W, True), 8)


@pytest.mark.parametrize("ql", [3, 8])
@pytest.mark.parametrize("path", [{"merge": True}, {"splits": 1}, {"splits": 2}, {"splits": 8}], ids=str)
@torch.inference_mode()
def test_padding_requests_write_nothing(ql, path):
    """Rows of requests with ``seq_len < ql`` keep the output's previous, non-zero content."""
    require_gfx950()
    seqs = [70000, 0, ql - 1, W + ql, 1, 40000, 0, 2 * ql]
    q, kv, bt, sl = make_batch(seqs, ql, seed=8)
    out = torch.full_like(q, 3.0)
    swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, True, out, **path)
    check_close(out, decode_reference(q, kv, bt, sl, ql, SCALE, W, True), ql)
    for r, s in enumerate(seqs):
        if s < ql:
            assert (out[r * ql:(r + 1) * ql] == 3.0).all(), r
