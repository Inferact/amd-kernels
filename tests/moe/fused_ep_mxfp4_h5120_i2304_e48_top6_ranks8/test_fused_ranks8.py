# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``ExpertParallel`` on 8 GPUs: the fused dispatch / experts / combine of every rank's tokens equals ``reference.py``
(cosine >= 0.99999 over the output, each row >= 0.9999) for uniform, skewed and all-to-rank-0 routing, MXFP8 and bf16
rows, unequal and empty ranks, ids that are not routed, 48, 49, 56 and 63 experts per rank; two runs and a CUDA graph
replay with new inputs are bitwise identical to the eager run; nothing compiles after the warm-up. Skipped with fewer
than 8 GPUs (``AKR_OVERSUBSCRIBE=1`` runs the 8 ranks on the GPUs there are: a plumbing check only).

Large M (``test_large_*``, ``test_chunked_*``, ``test_shared_*``; capacity ``tm`` 2048 and 16384, the runtime chunk loop
of the dispatch, the shared-expert addend): written but off until ``AKR_LARGE_M=1`` (they take minutes and 4 GB more per
GPU; ``W3_RUNBOOK.md``). They sample tokens across the whole range (first, last, around every dispatch workgroup's
boundary, random) because a token's row is independent of the others and a plain first-24 never touches the high arena
rows, ready counters and scratch offsets; ``test_chunked_*`` compares one call at ``tm`` with sixteen 1024-token calls
of a default object bit for bit; the all-to-one-rank case (``hot``, 16384 tokens on every rank) is the worst case of
the arena sizes (8 x 16384 x 6 rows on one rank)."""

import os

import pytest
import torch
import torch.distributed as dist
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import ExpertParallel, ExpertWeights
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import reference as ref
from tests.multi_gpu8 import run_on_8_gpus

from . import workload as wl

WORLD = 8
CHECKED = 24  # tokens per rank compared with the reference (a token's row is independent of the others)
SAMPLED = 8  # per kind (first, last, workgroup boundaries, random) at the large capacities
LARGE = pytest.mark.skipif(os.environ.get("AKR_LARGE_M") != "1", reason="large-M GPU cases run later: AKR_LARGE_M=1")


def checked_tokens(m, tm, seed):
    """The tokens of a rank compared with the reference: the first ``CHECKED`` up to the default capacity; above it the
    first and last 8, 8 around each of a few dispatch-workgroup boundaries (``k * ceil(m / nd)``) and 16 random."""
    if tm <= 1024 or m <= CHECKED:
        return list(range(min(m, CHECKED)))
    nd = host.dispatch_nd(tm)
    tc = -(-m // nd)
    picks = set(range(SAMPLED)) | set(range(m - SAMPLED, m))
    for k in (1, nd // 2, nd - 1):
        b = k * tc
        picks |= {t for t in range(b - SAMPLED // 2, b + SAMPLED // 2) if 0 <= t < m}
    picks |= set(torch.randint(0, m, (16,), generator=torch.Generator().manual_seed(seed)).tolist())
    return sorted(picks)


def _cos(a, b):
    return (torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item(),
            torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item())


def worker(rank, errors, epr, cases, graph_cases, tm=1024, shared=False):
    from flydsl.compiler.jit_function import MlirCompiler

    dev = torch.device("cuda", torch.cuda.current_device())
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    w = ExpertWeights.from_row_major(*raws[rank])
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, tm=tm)
    ep.warm_up(w, shared=shared)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, bf16, bad_ids) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 31 * ci + rank, dev, epr)
            ids, tw = ids[:m], tw[:m]
            if bad_ids and m > 2:
                ids[1, 2] = -1
                ids[2, 0] = epr * WORLD + 5
            x, codes, scales = wl.make_tokens(max(m, 1), 77 * ci + rank, dev)
            x, codes, scales = x[:m], codes[:m], scales[:m]
            args = (x, None) if bf16 else (codes, scales)
            out = ep(*args, w, tw, ids)
            torch.cuda.synchronize()
            again = ep(*args, w, tw, ids)
            torch.cuda.synchronize()
            tag = f"rank {rank} case {ci} {kind} counts {counts} {'bf16' if bf16 else 'mxfp8'}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            # other tokens on the same routes (the same arena rows and slots), then the first tokens again
            x2, c2, s2 = wl.make_tokens(max(m, 1), 1000 + 77 * ci + rank, dev)
            ep(*((x2[:m], None) if bf16 else (c2[:m], s2[:m])), w, tw, ids)
            third = ep(*args, w, tw, ids)
            torch.cuda.synchronize()
            if not torch.equal(out, third):
                errors.append(f"{tag}: the run after other tokens on the same routes differs")
            pick = checked_tokens(m, tm, ci)
            if pick:
                sel = torch.tensor(pick, device=dev)
                q, s = ref.quantize_mxfp8(x[sel]) if bf16 else (codes[sel], scales[sel])
                want = ref.ep_reference(q, s, raws, tw[sel], ids[sel])
                cos, row = _cos(out[sel], want)
                if not (cos >= 0.99999 and row >= 0.9999):
                    errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
                if torch.isnan(out.float()).any():
                    errors.append(f"{tag}: NaN")
            if shared:  # the combine's addend: bit for bit the staged ``routed + shared``, also in place
                sh = torch.randn((m, wl.H), device=dev, generator=torch.Generator(device=dev).manual_seed(rank + ci)
                                 ).bfloat16()
                fused = ep(*args, w, tw, ids, shared=sh)
                torch.cuda.synchronize()
                if not torch.equal(fused, out + sh):
                    errors.append(f"{tag}: fused shared addend differs from routed + shared")
        # CUDA graph: replay with new inputs equals the eager run on them, bit for bit
        for graph_counts in graph_cases:
            m = graph_counts[rank]
            sx, _, _ = wl.make_tokens(max(m, 1), 5 + rank, dev)
            sids, stw = wl.make_routes(max(m, 1), WORLD, "uniform", 9 + rank, dev, epr)
            sx, sids, stw = sx[:m], sids[:m], stw[:m]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = ep(sx, None, w, stw, sids)
            for seed in (1, 2, 3):
                nx, _, _ = wl.make_tokens(max(m, 1), seed * 10 + rank, dev)
                nids, ntw = wl.make_routes(max(m, 1), WORLD, "uniform", seed * 10 + rank, dev, epr)
                sx.copy_(nx[:m])
                sids.copy_(nids[:m])
                stw.copy_(ntw[:m])
                g.replay()
                torch.cuda.synchronize()
                eager = ep(sx, None, w, stw, sids)
                torch.cuda.synchronize()
                if not torch.equal(gout, eager):
                    errors.append(f"rank {rank}: graph of {graph_counts} replay {seed} differs from eager")
    finally:
        MlirCompiler.compile = orig


UNIFORM = [16] * WORLD


def test_ranks8_experts48():
    cases = [
        ("uniform", UNIFORM, True, False),
        ("uniform", [64] * WORLD, False, True),
        ("skew", [192] * WORLD, True, False),
        ("hot", [0, 5, 300, 64, 1, 0, 128, 33], True, False),
        ("uniform", [768] * WORLD, True, False),
    ]
    graphs = [[64] * WORLD, [768] * WORLD, [768, 1, 0, 33, 200, 64, 5, 128]]
    run_on_8_gpus(worker, 48, cases, graphs, timeout=1800)


def test_ranks8_experts49():
    # one replica slot per rank: the geometry of vLLM's shipped DeepSeek-V4.1 expert plan (S = 49), decode rows
    # up to 1024 per rank
    cases = [
        ("skew", [16] * WORLD, True, False),
        ("uniform", [848] * WORLD, True, False),
        ("hot", [1024, 0, 5, 300, 64, 1, 128, 33], True, False),
    ]
    run_on_8_gpus(worker, 49, cases, [[64] * WORLD, [848] * WORLD], timeout=1800)


def test_ranks8_experts56():
    cases = [("uniform", [64] * WORLD, True, False), ("skew", [160] * WORLD, False, False)]
    run_on_8_gpus(worker, 56, cases, [[32] * WORLD], timeout=1800)


def test_ranks8_experts63():
    cases = [("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True, True)]
    run_on_8_gpus(worker, 63, cases, [[24] * WORLD], timeout=1800)


def worker_chunked(rank, errors, epr, tm, counts, kind):
    """One call of a ``tm`` object equals ``host.chunk_plan`` calls of a default (1024) object, bit for bit."""
    dev = torch.device("cuda", torch.cuda.current_device())
    w = ExpertWeights.from_row_major(*wl.make_experts(100 + rank, dev, epr))
    big = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, tm=tm)
    small = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr)
    big.warm_up(w)
    small.warm_up(w)
    m = counts[rank]
    ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 31 + rank, dev, epr)
    ids, tw = ids[:m], tw[:m]
    x, _, _ = wl.make_tokens(max(m, 1), 77 + rank, dev)
    x = x[:m]
    got = big(x, None, w, tw, ids, rows_hint=max(counts))
    torch.cuda.synchronize()
    parts = [small(x[lo:hi], None, w, tw[lo:hi], ids[lo:hi], rows_hint=hint)
             for lo, hi, hint in host.chunk_plan(m, max(counts), 1024)]
    torch.cuda.synchronize()
    want = torch.cat(parts) if parts else got
    if not torch.equal(got, want):
        bad = (got != want).any(dim=1).nonzero().flatten()
        errors.append(f"rank {rank} tm {tm} {kind} counts {counts}: {bad.numel()} of {m} rows differ from the "
                      f"1024-token calls, first {bad[:4].tolist()}")


@LARGE
def test_large_tm2048():
    cases = [
        ("uniform", [2048] * WORLD, True, False),
        ("skew", [2048, 1, 0, 1025, 2047, 512, 100, 1536], False, True),
        ("hot", [2048] * WORLD, True, False),  # every route of every rank on rank 0: 8 x 2048 x 6 rows
    ]
    run_on_8_gpus(worker, 49, cases, [[2048] * WORLD], 2048, timeout=3600)


@LARGE
def test_large_tm16384():
    cases = [
        ("uniform", [16384] * WORLD, True, False),
        ("skew", [16384] * WORLD, False, False),
        ("uniform", [16384, 1, 0, 4096, 8192, 512, 100, 16383], True, True),  # unequal, an idle rank, ids not routed
        ("hot", [16384] * WORLD, True, False),  # the worst case: all 8 x 16384 x 6 routes on rank 0 (786k rows)
        ("hot", [16384, 0, 5, 300, 64, 1, 128, 33], True, False),
    ]
    run_on_8_gpus(worker, 49, cases, [[2048] * WORLD], 16384, timeout=7200)


@LARGE
@pytest.mark.parametrize("epr", [48, 63])
def test_large_tm16384_experts(epr):
    run_on_8_gpus(worker, epr, [("skew", [8192] * WORLD, True, False)], [], 16384, timeout=3600)


@LARGE
@pytest.mark.parametrize("tm,counts,kind", [
    (2048, [2048] * 8, "uniform"),
    (16384, [16384] * 8, "uniform"),
    (16384, [16384] * 8, "hot"),
    (16384, [16384, 1, 0, 4096, 8192, 512, 100, 16383], "skew"),
])
def test_chunked_equals_default_capacity_calls(tm, counts, kind):
    run_on_8_gpus(worker_chunked, 49, tm, counts, kind, timeout=7200)


@LARGE
def test_shared_addend():
    """``fused(shared=s) == fused() + s`` bit for bit at 1, 64 and 2048 tokens and with an idle rank (also at large tm)."""
    cases = [("uniform", [1] * WORLD, True, False), ("uniform", [64] * WORLD, False, False),
             ("skew", [2048, 0, 5, 300, 64, 1, 128, 33], True, False)]
    run_on_8_gpus(worker, 49, cases, [], 2048, True, timeout=3600)
