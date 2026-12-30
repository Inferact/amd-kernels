# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``ExpertParallel`` on 8 GPUs (GLM-5.4 MXFP8 experts): the fused dispatch / experts / combine of every rank's tokens
equals ``reference.py`` (each row's cosine >= 0.9999; the cosine over the compared rows >= 0.99999, or >= 0.99996
below 16 compared rows, see ``_within``) for uniform, skewed and all-to-rank-0 routing, MXFP8 and bf16 rows, unequal
and empty ranks, with the group's largest count as ``rows_hint``, ranks padded to that count (rows without an expert:
0), ids that are not routed, 32, 33 and 63 experts per rank, the MXFP8 shared expert in the launch at 32 and 62 experts
per rank in every tier (and, under a lower token bound, the routed experts alone above it, also on some ranks only;
bf16 rows rejected); two runs and a CUDA graph replay with new inputs are bitwise identical to the eager run; nothing
compiles after the warm-up. Skipped with fewer than 8 GPUs
(``AKR_OVERSUBSCRIBE=1`` runs the 8 ranks on the GPUs there are: a plumbing check only)."""

import pytest
import torch
import torch.distributed as dist
from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import ExpertParallel, ExpertWeights
from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import reference as ref
from tests.multi_gpu8 import run_on_8_gpus

from . import workload as wl

WORLD = 8
CHECKED = 24  # first and last rows per rank compared with the reference (the last ones: a large call's later blocks)


FEW_ROWS = 16  # below this many compared rows the output cosine is that of one or a few rows


def _within(cos: float, row: float, rows: int) -> bool:
    """The reference bounds. The kernel quantizes ``silu(g) * u`` to MXFP8 and rounds each slot to bf16 after an fp32
    accumulation in another order than torch's, so a code or a bf16 slot may differ near a rounding tie; on these test
    weights (random full-range e4m3 codes) one such flip moves a whole row's cosine by up to about 2e-5. Every row is
    held to 0.9999. Over 16 or more rows the flips average out and the output is held to 0.99999; below that the
    output cosine is one or a few rows' and is held to 0.99996. Measured on these inputs with 4-10 extra draws of the
    few-row cases (8 ranks, 32 / 62 / 63 experts, MXFP8 and bf16 rows, with and without the shared expert): another
    GPU implementation of the same contract (an unfused MXFP8 MoE, expert by expert, summed in fp32) reaches 1 - cos
    2.2e-5 on 1-row ranks and 1.0e-5 from 16 rows; this kernel's error is below it or within 2 % of it in every case."""
    return row >= 0.9999 and cos >= (0.99999 if rows >= FEW_ROWS else 0.99996)


def _ends(n: int, device) -> torch.Tensor:
    """The first and the last ``CHECKED`` of ``n`` rows."""
    k = min(n, CHECKED)
    return torch.cat([torch.arange(k), torch.arange(max(k, n - k), n)]).to(device)


def _cos(a, b):
    return (torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item(),
            torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item())


def worker(rank, errors, epr, cases, graph_cases):
    """``call`` of a case: ``""`` (each rank its own rows), ``"hint"`` (and the largest count as ``rows_hint``) or
    ``"pad"`` (every rank padded to the largest count with ids -1, as a DP step is)."""
    from flydsl.compiler.jit_function import MlirCompiler

    dev = torch.device("cuda", torch.cuda.current_device())
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    w = ExpertWeights.from_row_major(*raws[rank])
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr)
    ep.warm_up(w)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, bf16, bad_ids, call) in enumerate(cases):
            n, largest = counts[rank], max(counts)
            m = largest if call == "pad" else n
            hint = largest if call else None
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 31 * ci + rank, dev, epr)
            ids, tw = ids[:m], tw[:m]
            if bad_ids and m > 2:
                ids[1, 2] = -1
                ids[2, 0] = epr * WORLD + 5
            ids[n:] = -1
            x, codes, scales = wl.make_tokens(max(m, 1), 77 * ci + rank, dev)
            x, codes, scales = x[:m], codes[:m], scales[:m]
            args = (x, None) if bf16 else (codes, scales)
            out = ep(*args, w, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            again = ep(*args, w, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            tag = f"rank {rank} case {ci} {kind} counts {counts} {'bf16' if bf16 else 'mxfp8'} {call}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            # other tokens on the same routes (the same arena rows and slots), then the first tokens again
            x2, c2, s2 = wl.make_tokens(max(m, 1), 1000 + 77 * ci + rank, dev)
            ep(*((x2[:m], None) if bf16 else (c2[:m], s2[:m])), w, tw, ids, rows_hint=hint)
            third = ep(*args, w, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            if not torch.equal(out, third):
                errors.append(f"{tag}: the run after other tokens on the same routes differs")
            if out[n:].count_nonzero():
                errors.append(f"{tag}: a pad row is not 0")
            if n:
                sel = _ends(n, dev)
                q, s = ref.quantize_mxfp8(x[sel]) if bf16 else (codes[sel], scales[sel])
                want = ref.ep_reference(q, s, raws, tw[sel], ids[sel])
                cos, row = _cos(out[sel], want)
                if not _within(cos, row, sel.numel()):
                    errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
                if torch.isnan(out.float()).any():
                    errors.append(f"{tag}: NaN")
        # CUDA graph: replay with new inputs equals the eager run on them, bit for bit
        for graph_counts, call in graph_cases:
            largest = max(graph_counts)
            m = largest if call == "pad" else graph_counts[rank]
            hint = largest if call else None
            sx, _, _ = wl.make_tokens(max(m, 1), 5 + rank, dev)
            sids, stw = wl.make_routes(max(m, 1), WORLD, "uniform", 9 + rank, dev, epr)
            sx, sids, stw = sx[:m], sids[:m], stw[:m]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = ep(sx, None, w, stw, sids, rows_hint=hint)
            for seed in (1, 2, 3):
                nx, _, _ = wl.make_tokens(max(m, 1), seed * 10 + rank, dev)
                nids, ntw = wl.make_routes(max(m, 1), WORLD, "uniform", seed * 10 + rank, dev, epr)
                sx.copy_(nx[:m])
                sids.copy_(nids[:m])
                if call == "pad":  # another number of pad rows in every replay
                    sids[graph_counts[(rank + seed) % WORLD]:] = -1
                stw.copy_(ntw[:m])
                g.replay()
                torch.cuda.synchronize()
                eager = ep(sx, None, w, stw, sids, rows_hint=hint)
                torch.cuda.synchronize()
                if not torch.equal(gout, eager):
                    errors.append(f"rank {rank}: graph of {graph_counts} {call} replay {seed} differs from eager")
    finally:
        MlirCompiler.compile = orig


C16 = [42, 0, 7, 15, 0, 9, 18, 38]  # rows per rank of a GLM-5.4 DEP8 step at 16 requests, two ranks idle
C96 = [252, 0, 40, 93, 0, 53, 106, 225]


def test_ranks8_experts32():
    # MTP K=3 rows (4 per request) from 4 to 96 a rank, the c16 / c96 spreads, the 64-row tier up to 1024 rows
    cases = [
        ("uniform", [4] * WORLD, True, False, ""),
        ("uniform", [16] * WORLD, True, False, ""),
        ("skew", [32] * WORLD, False, True, ""),
        ("uniform", [96] * WORLD, True, False, ""),
        ("hot", C16, True, False, ""),
        ("skew", C96, True, False, ""),
        ("uniform", [768] * WORLD, True, False, ""),
        ("skew", [1024] * WORLD, True, False, ""),
    ]
    graphs = [([16] * WORLD, ""), ([96] * WORLD, ""), ([168, 0, 26, 62, 0, 35, 71, 150], "")]
    run_on_8_gpus(worker, 32, cases, graphs, timeout=1800)


def test_ranks8_served_calls():
    # the calls of a serving step: bf16 rows with the group's largest count as the hint, idle ranks included, and the
    # same steps padded to that count; the last ones on both sides of the tier bounds (8 / 9, 48 / 49, 160 / 161)
    few = [2, 0, 1, 4, 0, 3, 8, 1]
    cases = [(kind, counts, True, False, call) for call in ("hint", "pad")
             for kind, counts in (("uniform", few), ("skew", C16), ("hot", C16), ("skew", C96), ("hot", C96),
                                  ("uniform", [600, 0, 64, 1024, 1, 448, 17, 96]))]
    cases += [("skew", [8, 9, 48, 49, 0, 160, 161, 1], True, False, "hint")]
    graphs = [(few, "hint"), (C16, "hint"), (few, "pad"), (C16, "pad"), (C96, "pad")]
    run_on_8_gpus(worker, 32, cases, graphs, timeout=1800)


def test_ranks8_experts33():
    # one redundant slot per rank (an EPLB placement)
    cases = [("skew", [16] * WORLD, True, False, ""), ("hot", [1024, 0, 5, 300, 64, 1, 128, 33], True, False, "")]
    run_on_8_gpus(worker, 33, cases, [([64] * WORLD, "")], timeout=1800)


def test_ranks8_experts63():
    cases = [("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True, True, "")]
    run_on_8_gpus(worker, 63, cases, [([24] * WORLD, "")], timeout=1800)


def shared_worker(rank, errors, epr, cases, graph_counts, bound=None):
    """The MXFP8 shared expert in the same launch (MXFP8 rows): ``ep_reference(shared_expert=...)`` where
    ``ExpertParallel.runs_shared_expert`` holds, else the routed experts alone (``w.routed()``), with the group's
    largest count as the hint or (``hinted`` False) each rank's own count, so the ranks may decide differently
    (``bound``: ``host.SHARED_TOKENS`` lowered to it); two runs and a graph replay bit for bit; nothing compiles after
    the warm-up."""
    from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import host
    from flydsl.compiler.jit_function import MlirCompiler

    shipped = host.SHARED_TOKENS  # the worker processes serve later tests too
    if bound is not None:
        host.SHARED_TOKENS = bound

    dev = torch.device("cuda", torch.cuda.current_device())
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_shared(500 + rank, dev)
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, shared_expert=True)
    ep.warm_up(w)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, hinted) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 31 * ci + rank, dev, epr)
            _, codes, scales = wl.make_tokens(max(m, 1), 77 * ci + rank, dev)
            ids, tw, codes, scales = ids[:m], tw[:m], codes[:m], scales[:m]
            hint = max(counts) if hinted else None
            sh = ep.runs_shared_expert(w, m, hint)
            wc = w if sh else w.routed()
            out = ep(codes, scales, wc, tw, ids, rows_hint=hint)
            again = ep(codes, scales, wc, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            tag = f"rank {rank} shared case {ci} {kind} counts {counts}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            if m:
                sel = _ends(m, dev)
                want = ref.ep_reference(codes[sel], scales[sel], raws, tw[sel], ids[sel], shared if sh else None)
                cos, row = _cos(out[sel], want)
                if not _within(cos, row, sel.numel()):
                    errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
        m = graph_counts[rank]
        hint = max(graph_counts)
        sids, stw = wl.make_routes(max(m, 1), WORLD, "uniform", 9 + rank, dev, epr)
        _, sc, ss = wl.make_tokens(max(m, 1), 5 + rank, dev)
        sids, stw, sc, ss = sids[:m], stw[:m], sc[:m], ss[:m]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = ep(sc, ss, w, stw, sids, rows_hint=hint)
        for seed in (1, 2):
            nids, ntw = wl.make_routes(max(m, 1), WORLD, "skew", seed * 10 + rank, dev, epr)
            _, nc, ns = wl.make_tokens(max(m, 1), seed * 10 + rank, dev)
            sids.copy_(nids[:m])
            stw.copy_(ntw[:m])
            sc.copy_(nc[:m])
            ss.copy_(ns[:m])
            g.replay()
            torch.cuda.synchronize()
            eager = ep(sc, ss, w, stw, sids, rows_hint=hint)
            torch.cuda.synchronize()
            if not torch.equal(gout, eager):
                errors.append(f"rank {rank}: shared graph replay {seed} differs from eager")
    finally:
        MlirCompiler.compile = orig
        host.SHARED_TOKENS = shipped


def test_ranks8_shared_expert():
    # the group's largest count as the hint: 16-row tiers (largest 8), 16- / 32-row (48), 64-row, idle ranks; the cases
    # with each rank's own count (the ranks' tiers differ)
    cases = [("uniform", [1, 8, 2, 0, 5, 8, 3, 4], True), ("skew", [16, 48, 9, 0, 33, 24, 48, 3], True),
             ("uniform", [5, 16, 48, 49, 0, 130, 300, 224], True), ("skew", [96] * WORLD, True),
             ("hot", [1, 0, 33, 64, 9, 0, 8, 192], True), ("uniform", [600, 3, 64, 0, 200, 448, 17, 96], False),
             ("skew", [1024] * WORLD, True)]
    run_on_8_gpus(shared_worker, 32, cases, [24, 64, 0, 7, 200, 48, 160, 96], timeout=1800)


def test_ranks8_shared_expert62():
    # NE_MAX - 1 local experts, the most a pool with the shared expert takes; a 512-token bound: a rank above it runs
    # the routed experts alone (the ranks decide differently with their own counts)
    cases = [("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True), ("skew", [700, 3, 64, 0, 200, 448, 17, 96], False),
             ("uniform", [640, 0, 449, 512, 1, 64, 600, 5], True)]
    run_on_8_gpus(shared_worker, 62, cases, [24] * WORLD, 512, timeout=1800)


def test_shared_expert_pool_rejects_bf16():
    ep = object.__new__(ExpertParallel)
    ep.shared_expert = True
    with pytest.raises(ValueError, match="MXFP8 rows only"):
        ep(torch.zeros((4, 6144), dtype=torch.bfloat16), None, None, None, None)
