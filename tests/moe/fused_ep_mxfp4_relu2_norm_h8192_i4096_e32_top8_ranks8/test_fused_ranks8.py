# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``ExpertParallel`` on 8 GPUs: the fused dispatch / experts / normalizing combine of every rank's tokens equals
``reference.py`` (cosine >= 0.99999 over the output, each row >= 0.9999) for uniform, skewed and all-to-rank-0 routing,
MXFP8 and bf16 rows, unequal and empty ranks, ids that are not routed, 32 and 33 experts per rank; two runs and a CUDA
graph replay with new inputs are bitwise identical to the eager run, also for calls in sequence that cross the row count
from which a rank pushes its rows from movers, both ways; nothing compiles after the warm-up. With w2 in the
row layout (``ExpertWeights.w2_rows``) every call and graph replay equals the shuffled layout's bit for bit. Owners
that form their rows' square sums in the combine and owners that read the producers' partials mix in one call, and the
calls after one where every owner formed its own still send partials to the owners that read them (combine inboxes
filled with NaN before every call). Skipped with fewer than 8 GPUs (``AKR_OVERSUBSCRIBE=1`` runs the 8 ranks on the
GPUs there are: a plumbing check only)."""

import ctypes
import dataclasses

import pytest
import torch
import torch.distributed as dist
from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import ExpertParallel, ExpertWeights
from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import reference as ref
from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.host import SQ_FROM, _hip
from tests.multi_gpu import run_on_gpus
from tests.multi_gpu8 import run_on_8_gpus

from . import workload as wl

WORLD = 8
CHECKED = 24  # tokens per rank compared with the reference (a token's row is independent of the others)


def _cos(a, b):
    return (torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item(),
            torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item())


class _Poisoned:
    """``ep`` with this rank's combine inbox and square-sum partials filled with NaN bytes before every (eager) call: a
    row or partial the call should have written and did not shows up in the output."""

    def __init__(self, ep):
        self.ep = ep

    def __call__(self, *args, **kwargs):
        ep, lay = self.ep, self.ep.layout
        torch.cuda.synchronize()
        dist.barrier()
        inbox = ctypes.c_void_p(ep.pool_addrs[ep.rank] + lay["slots"])
        with torch.cuda.device(ep.device):
            assert _hip().hipMemset(inbox, 0xFF, lay["total"] - lay["slots"]) == 0
        torch.cuda.synchronize()
        dist.barrier()
        return ep(*args, **kwargs)


def worker(rank, errors, epr, cases, graph_cases, fp8=False, w2_rows=False, poison=False):
    from flydsl.compiler.jit_function import MlirCompiler

    world = dist.get_world_size()
    dev = torch.device("cuda", torch.cuda.current_device())
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(world)]
    shuffled = ExpertWeights.from_row_major(*raws[rank])
    # ``w2_rows``: the checks run on the row layout, each call also against the shuffled layout's
    w = shuffled
    if w2_rows:
        from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.host import w2_shuffled_to_rows_

        w2 = shuffled.w2.clone()
        w2_shuffled_to_rows_(w2)
        w = dataclasses.replace(shuffled, w2=w2, w2_rows=True)
    if w2_rows and torch.equal(w.w2, shuffled.w2):
        errors.append(f"rank {rank}: the row layout left w2's bytes unchanged")
    ns = wl.make_norm_scale(epr * world, dev)
    ep = ExpertParallel(rank, world, dist.group.WORLD, dev, epr=epr)
    ep.warm_up(w, fp8_return=fp8)
    if w2_rows:
        ep.warm_up(shuffled, fp8_return=fp8)
    if poison:
        ep = _Poisoned(ep)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    def check(tag, out, q, s, tw, ids):
        """The first ``len(q)`` rows of ``out`` against the reference on the MXFP8 rows ``q`` / ``s``; no NaN."""
        k = q.shape[0]
        want = ref.ep_reference(q, s, raws, tw, ids, ns, wl.EPS, fp8_return=fp8)
        live = want.double().norm(dim=1) > 0
        if (out[:k][~live] != 0).any():
            errors.append(f"{tag}: unrouted tokens not zero")
        cos, row = _cos(out[:k][live], want[live]) if live.any() else (1.0, 1.0)
        if not (cos >= 0.99999 and row >= 0.9999):
            errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
        if torch.isnan(out.float()).any():
            errors.append(f"{tag}: NaN")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, bf16, bad_ids) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), world, kind, 31 * ci + rank, dev, epr)
            ids, tw = ids[:m], tw[:m]
            if bad_ids and m > 2:
                ids[1, 2] = -1
                ids[2, 0] = epr * world + 5
            x, codes, scales = wl.make_tokens(max(m, 1), 77 * ci + rank, dev)
            x, codes, scales = x[:m], codes[:m], scales[:m]
            args = (x, None) if bf16 else (codes, scales)
            out = ep(*args, w, tw, ids, ns, wl.EPS, fp8_return=fp8)
            torch.cuda.synchronize()
            again = ep(*args, w, tw, ids, ns, wl.EPS, fp8_return=fp8)
            torch.cuda.synchronize()
            tag = f"rank {rank} case {ci} {kind} counts {counts} {'bf16' if bf16 else 'mxfp8'}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            if w2_rows:
                base = ep(*args, shuffled, tw, ids, ns, wl.EPS, fp8_return=fp8)
                torch.cuda.synchronize()
                if not torch.equal(out, base):
                    errors.append(f"{tag}: the row layout differs from the shuffled layout")
            # other tokens on the same routes (the same arena rows and slots), then the first tokens again
            x2, c2, s2 = wl.make_tokens(max(m, 1), 1000 + 77 * ci + rank, dev)
            ep(*((x2[:m], None) if bf16 else (c2[:m], s2[:m])), w, tw, ids, ns, wl.EPS, fp8_return=fp8)
            third = ep(*args, w, tw, ids, ns, wl.EPS, fp8_return=fp8)
            torch.cuda.synchronize()
            if not torch.equal(out, third):
                errors.append(f"{tag}: the run after other tokens on the same routes differs")
            k = min(m, CHECKED)
            if k:
                q, s = ref.quantize_mxfp8(x[:k]) if bf16 else (codes[:k], scales[:k])
                check(tag, out, q, s, tw[:k], ids[:k])
        # CUDA graph: replay with new inputs equals the eager run on them, bit for bit
        for graph_counts in graph_cases:
            m = graph_counts[rank]
            sx, _, _ = wl.make_tokens(max(m, 1), 5 + rank, dev)
            sids, stw = wl.make_routes(max(m, 1), world, "uniform", 9 + rank, dev, epr)
            sx, sids, stw = sx[:m], sids[:m], stw[:m]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = ep(sx, None, w, stw, sids, ns, wl.EPS, fp8_return=fp8)
            for seed in (1, 2, 3):
                nx, _, _ = wl.make_tokens(max(m, 1), seed * 10 + rank, dev)
                nids, ntw = wl.make_routes(max(m, 1), world, "uniform", seed * 10 + rank, dev, epr)
                sx.copy_(nx[:m])
                sids.copy_(nids[:m])
                stw.copy_(ntw[:m])
                g.replay()
                torch.cuda.synchronize()
                eager = ep(sx, None, w, stw, sids, ns, wl.EPS, fp8_return=fp8)
                torch.cuda.synchronize()
                if not torch.equal(gout, eager):
                    errors.append(f"rank {rank}: graph of {graph_counts} replay {seed} differs from eager")
                if w2_rows:
                    base = ep(sx, None, shuffled, stw, sids, ns, wl.EPS, fp8_return=fp8)
                    torch.cuda.synchronize()
                    if not torch.equal(gout, base):
                        errors.append(f"rank {rank}: graph of {graph_counts} replay {seed} differs from shuffled")
        # rows_hint landing in DISPATCH[4] (161..192): compiled by warm_up, checked as the cases are
        hx, hc, hs = wl.make_tokens(16, 404 + rank, dev)
        hids, htw = wl.make_routes(16, world, "uniform", 404 + rank, dev, epr)
        for args in ((hx, None), (hc, hs)):
            tag = f"rank {rank} rows_hint 180 {'bf16' if args[1] is None else 'mxfp8'}"
            out = ep(*args, w, htw, hids, ns, wl.EPS, rows_hint=180, fp8_return=fp8)
            torch.cuda.synchronize()
            check(tag, out, hc, hs, htw, hids)
            if w2_rows:
                base = ep(*args, shuffled, htw, hids, ns, wl.EPS, rows_hint=180, fp8_return=fp8)
                torch.cuda.synchronize()
                if not torch.equal(out, base):
                    errors.append(f"{tag}: the row layout differs from the shuffled layout")
    finally:
        MlirCompiler.compile = orig


@pytest.mark.parametrize("w2_rows", [False, True])
def test_ranks8_experts32(w2_rows):
    cases = [
        ("uniform", [16, 16, 16, 16, 16, 16, 16, 3], True, False),
        ("uniform", [64] * WORLD, False, True),
        ("skew", [192] * WORLD, True, False),
        ("hot", [0, 5, 300, 64, 1, 0, 128, 33], True, False),
        ("uniform", [768] * WORLD, True, False),
        ("uniform", [1024] * WORLD, True, False),
        ("uniform", [64] * WORLD, True, False),
        ("uniform", [1024] * WORLD, False, False),
        ("skew", [384, 383, 500, 1000, 1, 769, 0, 448], True, True),  # both sender counts, parts of 0 to 8 rows
        ("hot", [1024] * WORLD, True, False),  # one rank receives every route: staged and direct row blocks in one call
    ]
    graphs = [[64] * WORLD, [768] * WORLD, [768, 1, 0, 33, 200, 64, 5, 3]]
    run_on_8_gpus(worker, 32, cases, graphs, False, w2_rows, timeout=2400)


@pytest.mark.parametrize("fp8", [False, True])
def test_ranks8_combine_forms_in_one_call(fp8):
    """Owners forming their square sums (8-wave, m >= SQ_FROM) and owners reading the producers' partials (8-wave below
    SQ_FROM, 4-wave, empty) in one call."""
    cases = [("skew", [1024, 100, 300, SQ_FROM, SQ_FROM - 1, 6, 0, 512], True, True)]
    run_on_8_gpus(worker, 32, cases, [], fp8, True, True, timeout=2400)


def test_ranks8_partials_after_all_owners_formed_their_own():
    """After a call where every owner formed its own square sums, the 8-wave rank 0 still sends partials to the 4-wave
    owners beside it."""
    cases = [
        ("uniform", [1024] * WORLD, False, False),
        ("uniform", [1024, 6, 6, 6, 6, 6, 6, 6], True, False),
        ("uniform", [300, 6, 6, 6, 6, 6, 6, 6], False, False),
        ("uniform", [1024] * 7 + [6], False, False),  # pushing ranks beside a 4-wave owner that reads their partials
    ]
    run_on_8_gpus(worker, 32, cases, [], False, True, True, timeout=2400)


def test_ranks8_experts33():
    cases = [("skew", [16] * WORLD, True, False), ("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True, True)]
    run_on_8_gpus(worker, 33, cases, [[24] * WORLD], timeout=2400)


@pytest.mark.parametrize("w2_rows", [False, True])
def test_ranks8_fp8_return(w2_rows):
    cases = [("uniform", [64, 64, 64, 3, 64, 64, 64, 64], True, True), ("skew", [192] * WORLD, False, False),
             ("hot", [0, 5, 300, 64, 1, 0, 128, 33], True, False), ("uniform", [1024] * WORLD, True, False)]
    run_on_8_gpus(worker, 32, cases, [[64] * WORLD, [768, 1, 0, 33, 200, 64, 5, 3]], True, w2_rows, timeout=2400)


def test_ranks4_experts32():
    cases = [("uniform", [32] * 4, True, True), ("hot", [0, 64, 128, 5], False, False)]
    run_on_gpus(worker, 32, cases, [[32] * 4], world=4, timeout=1800)


def test_ranks2_experts32():
    cases = [("uniform", [32] * 2, True, True), ("skew", [64, 0], False, False)]
    run_on_gpus(worker, 32, cases, [[32] * 2], world=2, timeout=1800)


def test_w2_row_layout_is_the_experts_package_s():
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import kernel
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import kernel as experts

    assert (kernel.W2R_SLICE, kernel.W2R_SWAP_BIT) == (experts.W2R_SLICE, experts.W2R_SWAP_BIT)
