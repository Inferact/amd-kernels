# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""FP8 paged index scorer + top-2048 against ``reference.py``: served row counts and widths, short rows, ties."""

import pytest
import torch
from amd_kernels.indexer.fp8_paged_score_topk_d128_h32_top2048 import host
from amd_kernels.indexer.fp8_paged_score_topk_d128_h32_top2048.reference import (
    LOGIT_RTOL,
    TOPK,
    check_selection,
    logits_reference,
)

from .inputs import make_inputs, require_gfx950


def run(inputs, **kwargs):
    rows = inputs["q_payload"].shape[0]
    idx = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    val = torch.full((rows, TOPK), 3.0, dtype=torch.float32, device="cuda")
    host._score_topk(**inputs, out_indices=idx, out_scores=val, **kwargs)
    torch.cuda.synchronize()
    return idx, val


def reference_logits(inputs):
    return logits_reference(
        inputs["q_payload"], inputs["weights"], inputs["cache"], inputs["block_table"],
        inputs["query_start_loc"], inputs["row_ends"],
    )


SHAPES = [
    (2, 1, 512),
    (3, 4, 8192),
    (3, 4, 32768),
    (8, 5, 12288),
    (13, 5, 24576),
    (20, 4, 16384),
    (48, 4, 8192),
    (2, 6, 40960),
    (2, 8, 8192),
    (100, 1, 4096),
    (66, 2, 8192),
]


@pytest.mark.parametrize("seqs,qlen,width", SHAPES)
def test_matches_reference(seqs, qlen, width):
    require_gfx950()
    inputs = make_inputs(seqs, qlen, width, seed=seqs + width)
    idx, val = run(inputs)
    logits = reference_logits(inputs)
    check_selection(idx, val, logits, rtol=LOGIT_RTOL)


def test_fp8_prefer_alias_not_shadowed_by_mxfp4():
    import amd_kernels.indexer as I
    cache = torch.empty(16, 64, 132, dtype=torch.uint8, device="meta")
    out = torch.empty(4, 2048, dtype=torch.int32, device="meta")
    assert I.fp8_paged_score_topk_prefer(4, 65536, cache=cache, out_indices=out) is True
    assert I.fp8_paged_score_topk_prefer(16, 1048576, cache=cache, out_indices=out) is False


def test_tied_scores_and_short_rows():
    require_gfx950()
    inputs = make_inputs(2, 2, 4096, seed=3, tied=True, lengths=[100, 3000])
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


@pytest.mark.parametrize("seqs,qlen,width", [(2, 6, 15360), (2, 8, 15360), (13, 5, 24576), (3, 1, 8192)])
def test_uniform_batches(seqs, qlen, width):
    """``uniform=True`` (every sequence has ``max_query_len`` rows) selects the same."""
    require_gfx950()
    inputs = make_inputs(seqs, qlen, width, seed=seqs + width)
    idx, val = run(inputs, uniform=True)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


@pytest.mark.parametrize("length", [512, 1500, 4000, 20000, 20480, 40000, 64000, 131072])
def test_chunk_size_ladder(length):
    """One sequence per bound the chunk size steps at (512 .. 2048 keys a chunk, up to 64 chunks)."""
    require_gfx950()
    inputs = make_inputs(2, 4, max(64, -(-length // 64) * 64), lengths=[length, length // 2 + 1], seed=length)
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


HOT = [
    ((28672, 32768, 6),),
    ((0, 512, 5), (30000, 32000, 4)),
    ((4096, 20480, 3),),
]


@pytest.mark.parametrize("hot", HOT)
def test_concentrated_scores(hot):
    """Chunks holding more selected keys than their lists: the merge scores them again."""
    require_gfx950()
    inputs = make_inputs(3, 4, 32768, seed=5, hot=hot)
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


@pytest.mark.parametrize("hot", HOT[:2])
def test_concentrated_scores_wide_batch(hot):
    """The same with whole rows a workgroup and half chunks a list (more than four sequences)."""
    require_gfx950()
    inputs = make_inputs(6, 4, 32768, seed=7, hot=hot)
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_short_empty_and_padding_rows():
    require_gfx950()
    inputs = make_inputs(5, 3, 8192, lengths=[1, 64, 2047, 2048, 8192], seed=2)
    inputs["row_ends"][0:2] = 0
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_strided_page_cache():
    require_gfx950()
    inputs = make_inputs(3, 4, 8192, seed=17, page_stride=8512)
    assert inputs["cache"].stride(0) == 8512
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_rows_past_the_last_sequence_are_padding():
    require_gfx950()
    inputs = make_inputs(3, 4, 16384, seed=9)
    rows = 12 + 5
    pad = lambda t, v=0: torch.cat((t, torch.full((5, *t.shape[1:]), v, dtype=t.dtype, device="cuda")))
    for name in ("q_payload", "weights"):
        inputs[name] = pad(inputs[name])
    inputs["row_ends"] = pad(inputs["row_ends"])
    idx, val = run(inputs)
    assert idx.shape[0] == rows
    assert (idx[12:] == -1).all() and (val[12:] == float("-inf")).all()
    logits = reference_logits({**inputs, "row_ends": inputs["row_ends"][:12]})
    check_selection(idx[:12], val[:12], logits, rtol=LOGIT_RTOL)


def test_tied_scores():
    require_gfx950()
    inputs = make_inputs(2, 2, 16384, lengths=[16384, 16000], seed=4, positive_weights=True, tied=True)
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)
    for row in range(val.shape[0]):
        live = val[row][idx[row] >= 0]
        assert (live == live[0]).all()


def test_negative_scores():
    require_gfx950()
    inputs = make_inputs(3, 4, 16384, seed=6)
    inputs["weights"] = -inputs["weights"].abs()
    idx, val = run(inputs)
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_repeated_calls_are_stable():
    require_gfx950()
    inputs = make_inputs(2, 2, 16384, lengths=[16384, 16000], seed=4, hot=((10000, 14000, 4),))
    first = run(inputs)
    for _ in range(20):
        idx, val = run(inputs)
        assert (idx >= 0).sum(1).tolist() == (first[0] >= 0).sum(1).tolist()
        assert torch.equal(val.sort(1).values, first[1].sort(1).values)
    check_selection(first[0], first[1], reference_logits(inputs), rtol=LOGIT_RTOL)


def test_deterministic():
    require_gfx950()
    inputs = make_inputs(6, 4, 24576, seed=8, hot=((10000, 14000, 4),))
    first = run(inputs)
    for _ in range(3):
        again = run(inputs)
        assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])


def test_two_streams_do_not_share_scratch():
    require_gfx950()
    ins = [make_inputs(3, 4, 16384, seed=11), make_inputs(5, 3, 24576, seed=12)]
    outs = [(torch.empty(i["q_payload"].shape[0], TOPK, dtype=torch.int32, device="cuda"),
             torch.empty(i["q_payload"].shape[0], TOPK, dtype=torch.float32, device="cuda")) for i in ins]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    torch.cuda.synchronize()
    for _ in range(10):
        for inp, (idx, val), stream in zip(ins, outs, streams):
            with torch.cuda.stream(stream):
                host._score_topk(**inp, out_indices=idx, out_scores=val)
        torch.cuda.synchronize()
        for inp, (idx, val) in zip(ins, outs):
            check_selection(idx, val, reference_logits(inp), rtol=LOGIT_RTOL)


def test_split_path_matches_fused():
    require_gfx950()
    inputs = make_inputs(4, 4, 16384, seed=13)
    idx, val = run(inputs)
    rows = inputs["q_payload"].shape[0]
    idx2 = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    val2 = torch.full((rows, TOPK), 3.0, dtype=torch.float32, device="cuda")
    host._score_topk(**inputs, out_indices=idx2, out_scores=val2, split=True)
    torch.cuda.synchronize()
    assert torch.equal(idx, idx2) and torch.equal(val, val2)
    check_selection(idx2, val2, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_cuda_graph_replay():
    require_gfx950()
    inputs = make_inputs(8, 5, 16384, seed=21)
    rows = inputs["q_payload"].shape[0]
    idx = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    val = torch.full((rows, TOPK), 3.0, dtype=torch.float32, device="cuda")
    host._score_topk(**inputs, out_indices=idx, out_scores=val)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        host._score_topk(**inputs, out_indices=idx, out_scores=val)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    check_selection(idx, val, reference_logits(inputs), rtol=LOGIT_RTOL)


def test_aiter_logits_match():
    """When AITER's gfx950 FP8 paged-logits kernel is importable, its logits agree with the reference and the
    selection matches."""
    require_gfx950()
    try:
        from aiter.ops.flydsl.kernels.mqa_logits.fp8_paged_mqa_logits_gfx950 import flydsl_fp8_paged_mqa_logits
    except ImportError:
        pytest.skip("AITER gfx950 paged-logits kernel not available")
    seqs, qlen, width = 3, 4, 8192
    inputs = make_inputs(seqs, qlen, width, seed=31)
    rows = seqs * qlen
    lens = torch.tensor(
        [int(inputs["row_ends"][s * qlen + qlen - 1]) for s in range(seqs)], dtype=torch.int32, device="cuda"
    )
    cache = inputs["cache"]
    kv4 = torch.as_strided(cache, (cache.shape[0], 64, 1, 132), (8448, 132, 1, 1))
    out = torch.empty(rows, width, dtype=torch.float32, device="cuda")
    flydsl_fp8_paged_mqa_logits(
        inputs["q_payload"].view(seqs, qlen, 32, 128), kv4, inputs["weights"], out, lens,
        inputs["block_table"], width, Preshuffle=True, KVBlockSize=64, SplitKV=1,
    )
    torch.cuda.synchronize()
    idx, val = run(inputs)
    for r in range(rows):
        check_selection(idx[r : r + 1], val[r : r + 1], [out[r, : int(inputs["row_ends"][r])]], rtol=LOGIT_RTOL)
