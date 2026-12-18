# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""swa_draft_block_bf16kv against its reference (contract), determinism, CUDA graph replay, no compile after warm-up,
and vLLM's Triton unified attention (the served path) when vLLM is importable."""

import flydsl.compiler as flyc
import pytest
import torch

from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import (
    check_close,
    decode_reference,
    swa_draft_block_bf16kv,
    warmup_swa_draft_block_bf16kv,
)

W, PAGE, SCALE = 32768, 64, 128**-0.5


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def make_batch(seqs, ql, seed=0, page=PAGE):
    """Requests with the given sequence lengths (0: a graph padding request), pages shuffled over a pool."""
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(seed)
    n = len(seqs)
    nblk = max(1, (max(seqs) + page - 1) // page)
    pages = n * nblk + 1
    bt = (torch.randperm(pages - 1, generator=gen)[: n * nblk] + 1).to(torch.int32).view(n, nblk)
    kv = (torch.randn(pages, 1, page, 256, generator=gen) * 2).to(torch.bfloat16)
    q = torch.randn(n * ql, 8, 128, generator=gen).to(torch.bfloat16)
    return q.to(dev), kv.to(dev), bt.contiguous().to(dev), torch.tensor(seqs, dtype=torch.int32, device=dev)


def run(q, kv, bt, sl, ql, causal=True, splits=None):
    out = torch.zeros_like(q)
    swa_draft_block_bf16kv(q, kv, bt, sl, ql, SCALE, W, causal, out, splits=splits)
    return out


CASES = [
    # (ql, sequence lengths)
    (6, [150000]),
    (6, [5000]),  # one request, fewer chunk pairs than workgroups in the grid
    (6, [3]),  # one request shorter than its query block: nothing written
    (8, [150000]),  # one request at 8 query positions
    (6, [150000, 113000, 0, 299999]),  # a padding request in the batch
    (8, [140000, 40, 32770, 32769, 65536, 7]),  # short contexts, window edges, seq < ql
    (6, [150000 + 37 * i for i in range(16)]),
    (8, [150000 + 37 * i for i in range(32)]),
    (7, [33000, 5000, 70000]),
]


@pytest.mark.parametrize("ql,seqs", CASES)
@torch.inference_mode()
def test_contract(ql, seqs):
    require_gfx950()
    q, kv, bt, sl = make_batch(seqs, ql)
    out = run(q, kv, bt, sl, ql)
    ref = decode_reference(q, kv, bt, sl, ql, SCALE, W, True)
    check_close(out, ref, ql)
    for r, s in enumerate(seqs):  # padding requests write nothing
        if s < ql:
            assert (out[r * ql:(r + 1) * ql] == 0).all()


@pytest.mark.parametrize("splits", [None, 1, 2, 8, 32])
@torch.inference_mode()
def test_splits_and_noncausal(splits):
    require_gfx950()
    seqs = [120000, 31000, 64]
    q, kv, bt, sl = make_batch(seqs, 6, seed=3)
    for causal in (True, False):
        out = run(q, kv, bt, sl, 6, causal, splits)
        check_close(out, decode_reference(q, kv, bt, sl, 6, SCALE, W, causal), 6)


@pytest.mark.parametrize("seqs", [[150000], [150000 + 37 * i for i in range(6)], [150000 + 37 * i for i in range(16)]])
@torch.inference_mode()
def test_values_beyond_fp16(seqs):
    """V far beyond the fp16 range: the split partials must keep it (fp32)."""
    require_gfx950()
    q, kv, bt, sl = make_batch(seqs, 6, seed=11)
    kv[..., 128:] *= 3e4
    out = run(q, kv, bt, sl, 6)
    assert torch.isfinite(out.float()).all()
    check_close(out, decode_reference(q, kv, bt, sl, 6, SCALE, W, True), 6)


@pytest.mark.parametrize("n", [1, 3, 12])
@torch.inference_mode()
def test_deterministic_and_graph_replay(n):
    require_gfx950()
    ql, seqs = 6, [150000 + 11 * i for i in range(n)]
    q, kv, bt, sl = make_batch(seqs, ql, seed=5)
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
    q2 = torch.randn_like(q.float()).to(torch.bfloat16)
    q.copy_(q2)
    sl.add_(3)  # new positions: the graph reads the lengths from device memory
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(q, kv, bt, sl, ql))


@pytest.mark.parametrize("max_reqs", [4, 64])
@torch.inference_mode()
def test_no_compile_after_warmup(monkeypatch, max_reqs):
    require_gfx950()
    warmup_swa_draft_block_bf16kv(torch.device("cuda"), ql=6, window=W, block_size=PAGE, max_reqs=max_reqs)
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", "?"))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting)
    for n in (n for n in (1, 3, 5, 9, 17, 33, 64) if n <= max_reqs):
        q, kv, bt, sl = make_batch([40000] * n, 6, seed=n)
        run(q, kv, bt, sl, 6)
    assert not compiled, compiled


@pytest.mark.parametrize("ql,n", [(6, 1), (6, 8), (8, 4), (6, 32)])
@torch.inference_mode()
def test_matches_vllm_triton(ql, n):
    require_gfx950()
    tua = pytest.importorskip("vllm.v1.attention.ops.triton_unified_attention")
    seqs = [150000 + 101 * i for i in range(n)]
    q, kv, bt, sl = make_batch(seqs, ql, seed=7)
    out = run(q, kv, bt, sl, ql)
    ref = torch.empty_like(q)
    kc, vc = kv.transpose(1, 2).split(128, dim=-1)
    one = torch.ones(1, dtype=torch.float32, device=q.device).expand(n, 1)
    cu = torch.arange(n + 1, dtype=torch.int32, device=q.device) * ql
    tua.unified_attention(q=q, k=kc, v=vc, out=ref, cu_seqlens_q=cu, max_seqlen_q=ql, seqused_k=sl,
                          max_seqlen_k=max(seqs), softmax_scale=SCALE, causal=True, window_size=(W - 1, 0),
                          block_table=bt, softcap=0, q_descale=None, k_descale=one, v_descale=one)
    cos = torch.nn.functional.cosine_similarity(out.double().flatten(), ref.double().flatten(), dim=0)
    assert float(cos) > 0.99999, float(cos)
