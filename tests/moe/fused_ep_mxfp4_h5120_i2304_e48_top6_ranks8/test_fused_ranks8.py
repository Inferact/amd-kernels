# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``ExpertParallel`` on 8 GPUs: the fused dispatch / experts / combine of every rank's tokens equals ``reference.py``
(cosine >= 0.99999 over the output, each row >= 0.9999) for uniform, skewed and all-to-rank-0 routing, MXFP8 and bf16
rows, unequal and empty ranks, ids that are not routed, 48, 49, 56 and 63 experts per rank, an FP8 shared expert in the
launch at 49 and 62 experts per rank in every tier (64-row shared blocks in the 128-row tier; and, under a lower token
bound, the routed experts alone above it, also on some ranks only; bf16 rows rejected); the MXFP8 return
(``fp8_return``, with the shared expert, and the routed experts alone on MXFP8 and bf16 rows) against its contract, also
where the ranks run different tiers; the MXFP4 dispatch (``fp4_dispatch``, with the shared expert and MXFP8 rows, also
with the MXFP8 return, and without it on bf16 rows) against its contract and its arena rows bit for bit against
``reference.quantize_mxfp4``; the register MXFP8 return epilogue and the one-record item decode (``reg_epilogue``,
``record_decode``) bit for bit against the same pool without them, also with only some ranks using them; the mixed
blocks and the tile-major order bit for bit against the calls without them; two runs and a CUDA graph replay with new
inputs are bitwise identical to the eager run; nothing compiles after the warm-up; the MXFP8-return and MXFP4-dispatch
control words across the epoch's wrap (seeded near 2^31 and 2^32); early record-slot claims (``early_claims``) bit for
bit against the late claim. Skipped with fewer than 8 GPUs (``AKR_OVERSUBSCRIBE=1`` runs the 8 ranks on the GPUs there
are: a plumbing check only)."""

import ctypes

import pytest
import torch
import torch.distributed as dist
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import ExpertParallel, ExpertWeights
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import reference as ref
from tests.multi_gpu8 import run_on_8_gpus

from . import workload as wl

WORLD = 8
CHECKED = 24  # tokens per rank compared with the reference (a token's row is independent of the others)


def _cos(a, b):
    return (torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item(),
            torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1).min().item())


def worker(rank, errors, epr, cases, graph_cases):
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
            k = min(m, CHECKED)
            if k:
                q, s = ref.quantize_mxfp8(x[:k]) if bf16 else (codes[:k], scales[:k])
                want = ref.ep_reference(q, s, raws, tw[:k], ids[:k])
                cos, row = _cos(out[:k], want)
                if not (cos >= 0.99999 and row >= 0.9999):
                    errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
                if torch.isnan(out.float()).any():
                    errors.append(f"{tag}: NaN")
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


def shared_worker(rank, errors, epr, cases, graph_counts, bound=None, checked=CHECKED, split=False):
    """The FP8 shared expert in the same launch (MXFP8 rows): ``ep_reference(shared_expert=...)`` where
    ``ExpertParallel.runs_shared_expert`` holds, else the routed experts alone (``w.routed()``), with the group's
    largest count as the hint or (``hinted`` False) each rank's own count, so the ranks may decide differently
    (``bound``: ``host.SHARED_TOKENS`` lowered to it; ``checked``: the first and last rows compared, None: every row);
    two runs and a graph replay bit for bit; nothing compiles after the warm-up. ``split``: a pool with
    ``shared_split``, every call also bit for bit against the same call without it and with it on the odd ranks only."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host
    from flydsl.compiler.jit_function import MlirCompiler

    shipped = host.SHARED_TOKENS  # the worker processes serve later tests too
    if bound is not None:
        host.SHARED_TOKENS = bound

    dev = torch.device("cuda", torch.cuda.current_device())
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev)
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, shared_expert=True, shared_split=split)
    for on in (False, True) if split else (False,):
        ep.shared_split = on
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
            for on in (False, rank % 2 == 1) if split else ():
                ep.shared_split = on
                other = ep(codes, scales, wc, tw, ids, rows_hint=hint)
                torch.cuda.synchronize()
                ep.shared_split = True
                if not torch.equal(out, other):
                    errors.append(f"{tag}: differs with shared_split {on} on this rank")
            k = min(m, checked or m)
            if k:  # the first and the last checked rows (the last shared row blocks of a large call)
                sel = torch.cat([torch.arange(k), torch.arange(max(k, m - k), m)]).to(dev)
                want = ref.ep_reference(codes[sel], scales[sel], raws, tw[sel], ids[sel], shared if sh else None)
                cos, row = _cos(out[sel], want)
                if not (cos >= 0.99999 and row >= 0.9999):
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
    # the group's largest count as the hint: 16-row tiers (largest 8), 16- / 32-row (48), 64-row (up to 512), idle
    # ranks; the cases with each rank's own count (the ranks' tiers differ)
    cases = [("uniform", [1, 8, 2, 0, 5, 8, 3, 4], True), ("skew", [16, 48, 9, 0, 33, 24, 48, 3], True),
             ("uniform", [5, 16, 48, 49, 0, 130, 300, 224], True), ("skew", [96] * WORLD, True),
             ("hot", [1, 0, 33, 64, 9, 0, 8, 192], True), ("uniform", [600, 3, 64, 0, 200, 448, 17, 96], False),
             ("uniform", [512, 3, 470, 0, 449, 500, 17, 96], True), ("skew", [512] * WORLD, True),
             ("hot", [480, 0, 33, 64, 9, 0, 8, 512], True), ("uniform", [600, 449, 512, 0, 480, 3, 17, 500], False)]
    run_on_8_gpus(shared_worker, 49, cases, [24, 64, 0, 7, 200, 48, 160, 96], timeout=1800)


def test_ranks8_shared_expert_128_row_tier():
    # the 128-row tier (above 512 tokens or rows hint): 64-row shared blocks whose GEMM1 tiles all run before the
    # arrival wait (16 blocks at 1024 tokens: two passes over the non-dispatch workgroups), ranks with few or no rows
    # in it, and each rank's own count (the tiers differ between the ranks)
    cases = [("uniform", [768] * WORLD, True), ("skew", [600, 3, 64, 0, 200, 448, 17, 96], True),
             ("hot", [1024, 0, 5, 300, 64, 1, 128, 33], True), ("uniform", [700, 513, 1, 0, 520, 900, 17, 96], False),
             ("skew", [1024] * WORLD, True)]
    run_on_8_gpus(shared_worker, 49, cases, [768, 600, 0, 7, 200, 48, 513, 96], timeout=1800)


def test_ranks8_shared_expert_128_row_tier_every_row():
    # every row against the reference with shared_split: the shared GEMM2 tiles over the XCD queues by column tile
    # (several blocks per expert, so per-XCD queues), 1-16 shared blocks per rank and none on an idle rank; bit for
    # bit against the calls without it
    cases = [("hot", [768] * WORLD, True), ("skew", [600, 3, 64, 0, 200, 448, 17, 96], True),
             ("skew", [1024] * WORLD, True)]
    run_on_8_gpus(shared_worker, 49, cases, [768, 600, 0, 7, 200, 48, 513, 96], None, None, True, timeout=1800)


def test_ranks8_shared_expert62():
    # NE_MAX - 1 local experts, the most a pool with the shared expert takes; a 512-token bound: a rank above it runs
    # the routed experts alone (the ranks decide differently with their own counts)
    cases = [("uniform", [48, 0, 17, 130, 1, 64, 300, 5], True), ("skew", [700, 3, 64, 0, 200, 448, 17, 96], False),
             ("uniform", [512, 0, 449, 480, 1, 64, 300, 5], True), ("uniform", [640, 0, 449, 512, 1, 64, 600, 5], True),
             ("skew", [900, 3, 520, 0, 200, 512, 17, 96], False)]
    run_on_8_gpus(shared_worker, 62, cases, [24] * WORLD, 512, timeout=1800)


def test_shared_expert_pool_rejects_bf16():
    ep = object.__new__(ExpertParallel)
    ep.shared_expert = True
    with pytest.raises(ValueError, match="MXFP8 rows only"):
        ep(torch.zeros((4, 5120), dtype=torch.bfloat16), None, None, None, None)


def fp8_return_worker(rank, errors, cases, graph_counts, shared_expert=True, bf16=False):
    """``ExpertParallel(fp8_return=True)`` (``shared_expert``: with the FP8 shared expert, else the routed experts
    alone; ``bf16``: on bf16 rows, else MXFP8): where every rank runs the 128-row tier, the output against
    ``reference.ep_reference(mxfp8_return=True)`` (cosine >= 0.99995, each row >= 0.9995); where the ranks' tiers
    differ, and below the tier, the call returns bf16: the bf16 contract; two runs and a graph replay bit for bit;
    nothing compiles after the warm-up."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host
    from flydsl.compiler.jit_function import MlirCompiler

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev) if shared_expert else None
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, shared_expert=shared_expert, fp8_return=True)
    ep.warm_up(w)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, hinted) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 41 * ci + rank, dev, epr)
            x, codes, scales = wl.make_tokens(max(m, 1), 97 * ci + rank, dev)
            ids, tw, x, codes, scales = ids[:m], tw[:m], x[:m], codes[:m], scales[:m]
            hint = max(counts) if hinted else None
            args = (x, None) if bf16 else (codes, scales)  # the dispatch quantizes bf16 rows to (codes, scales)
            out = ep(*args, w, tw, ids, rows_hint=hint)
            again = ep(*args, w, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            tag = f"rank {rank} fp8_return case {ci} {kind} counts {counts}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            k = min(m, CHECKED)
            if not k:
                continue
            sel = torch.cat([torch.arange(k), torch.arange(max(k, m - k), m)]).to(dev)
            f8 = all(host._mxfp8_return(host.config_for(host.sized_tokens(c, hint))[0], host.sized_tokens(c, hint))
                     for c in counts)
            want = ref.ep_reference(codes[sel], scales[sel], raws, tw[sel], ids[sel], shared, mxfp8_return=f8)
            cos, row = _cos(out[sel], want)
            lo, lo_row = (0.99995, 0.9995) if f8 else (0.99999, 0.9999)
            if not (cos >= lo and row >= lo_row):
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
                errors.append(f"rank {rank}: fp8_return graph replay {seed} differs from eager")
    finally:
        MlirCompiler.compile = orig


def test_ranks8_fp8_return():
    # the 128-row tier with the group's hint (uniform, all-to-rank-0, skewed, 1024 tokens), the ranks' own counts
    # (tiers differ: the call returns bf16), a call below the tier, and the 64-row tier sized for 512 tokens (MXFP8
    # return) and for 510 (bf16 return)
    cases = [("uniform", [768] * WORLD, True), ("hot", [600, 0, 5, 300, 64, 1, 128, 33], True),
             ("skew", [1024] * WORLD, True), ("uniform", [700, 513, 1, 0, 520, 900, 17, 96], False),
             ("skew", [600, 3, 64, 0, 200, 448, 17, 96], False), ("uniform", [96] * WORLD, True),
             ("skew", [432] * WORLD, True), ("uniform", [255] * WORLD, True)]
    run_on_8_gpus(fp8_return_worker, cases, [768, 600, 0, 7, 200, 48, 513, 96], timeout=1800)


# the 128-row tier, the 64-row tier sized for 512 tokens (MXFP8 return without MXFP4 rows), ranks in different tiers
FP8_RETURN_ROUTED = [("uniform", [768] * WORLD, True), ("hot", [600, 0, 5, 300, 64, 1, 128, 33], True),
                     ("skew", [432] * WORLD, True), ("uniform", [700, 513, 1, 0, 520, 900, 17, 96], False),
                     ("uniform", [96] * WORLD, True)]


def test_ranks8_fp8_return_routed():
    # a pool without the shared expert: the routed experts' MXFP8 return on MXFP8 rows
    run_on_8_gpus(fp8_return_worker, FP8_RETURN_ROUTED, [768, 600, 0, 7, 200, 48, 513, 96], False, timeout=1800)


def test_ranks8_fp8_return_bf16():
    # bf16 rows (quantized in the dispatch), the routed experts' MXFP8 return
    run_on_8_gpus(fp8_return_worker, FP8_RETURN_ROUTED, [768, 600, 0, 7, 200, 48, 513, 96], False, True, timeout=1800)


def _own_arena_rows(ep, m):
    """This rank's MXFP4 receive rows ``me * TM`` .. ``+ m`` of its own pool: codes ``[m, 2560]``, e8m0
    ``[m, 160]``."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8.kernel import TM

    hip = host._hip()
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    out = []
    for key, width in (("rx", ref.H // 2), ("rxs", ref.H // 32)):
        t = torch.empty((m, width), dtype=torch.uint8, device=ep.device)
        src = ep.pool_addrs[ep.rank] + ep.layout[key] + ep.rank * TM * width
        assert hip.hipMemcpy(t.data_ptr(), src, m * width, 3) == 0  # device to device
        out.append(t)
    return out


def fp4_dispatch_worker(rank, errors, cases, graph_counts, shared_expert, fp8_return, fp4_gemm2=False):
    """``ExpertParallel(fp4_dispatch=True)`` (``shared_expert``: with the FP8 shared expert and MXFP8 rows, else MXFP8
    and bf16 rows; ``fp8_return``: and the MXFP8 return; ``fp4_gemm2``: and the MXFP4 activations, FP4 x FP4 GEMM2):
    where the group's hint is above ``FP4_DISPATCH_HINT`` the output against
    ``reference.ep_reference(mxfp4_dispatch=True, mxfp4_gemm2=fp4_gemm2)`` (cosine >= 0.99999, each row >= 0.9999;
    with the MXFP8 return its bounds) and the rows the rank sent to itself bit for bit against
    ``reference.quantize_mxfp4``;
    other calls (lower hint, or each rank's own count) the MXFP8 contract; two runs and a graph replay bit for bit;
    nothing compiles after the warm-up."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host
    from flydsl.compiler.jit_function import MlirCompiler

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev) if shared_expert else None
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, shared_expert=shared_expert,
                        fp8_return=fp8_return, fp4_dispatch=True, fp4_gemm2=fp4_gemm2)
    ep.warm_up(w)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, hinted) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 43 * ci + rank, dev, epr)
            x, codes, scales = wl.make_tokens(max(m, 1), 89 * ci + rank, dev)
            ids, tw, x, codes, scales = ids[:m], tw[:m], x[:m], codes[:m], scales[:m]
            hint = max(counts) if hinted else None
            a4 = host._fp4_call(hint)
            f8 = fp8_return and all(host._mxfp8_return(host.config_for(host.sized_tokens(c, hint))[0],
                                                       host.sized_tokens(c, hint)) for c in counts)
            for bf16 in (False,) if shared_expert else (False, True):
                args = (x, None) if bf16 else (codes, scales)
                out = ep(*args, w, tw, ids, rows_hint=hint)
                again = ep(*args, w, tw, ids, rows_hint=hint)
                torch.cuda.synchronize()
                tag = (f"rank {rank} fp4_dispatch{' fp4_gemm2' if fp4_gemm2 else ''} case {ci} {kind} counts {counts} "
                       f"hint {hint} {'bf16' if bf16 else 'mxfp8'}")
                if not torch.equal(out, again):
                    errors.append(f"{tag}: two runs differ")
                if not m:
                    continue
                if a4:  # the rows this rank sent to itself (tokens with a route to one of its experts)
                    mine = ((ids >= rank * epr) & (ids < (rank + 1) * epr)).any(1)
                    got_c, got_s = _own_arena_rows(ep, m)
                    want_c, want_s = ref.quantize_mxfp4(x if bf16 else ref.dequant_mxfp8(codes, scales))
                    if not (torch.equal(got_c[mine], want_c[mine]) and torch.equal(got_s[mine], want_s[mine])):
                        bad = (got_c[mine] != want_c[mine]).sum().item(), (got_s[mine] != want_s[mine]).sum().item()
                        errors.append(f"{tag}: MXFP4 arena rows differ (code bytes, scales) {bad}")
                k = min(m, CHECKED)
                sel = torch.cat([torch.arange(k), torch.arange(max(k, m - k), m)]).to(dev)
                if bf16 and not a4:
                    q, s = ref.quantize_mxfp8(x[sel])
                else:
                    q, s = (x[sel], None) if bf16 else (codes[sel], scales[sel])
                want = ref.ep_reference(q, s, raws, tw[sel], ids[sel], shared, mxfp8_return=f8, mxfp4_dispatch=a4,
                                        mxfp4_gemm2=a4 and fp4_gemm2)
                cos, row = _cos(out[sel], want)
                lo, lo_row = (0.99995, 0.9995) if f8 else (0.99999, 0.9999)
                if not (cos >= lo and row >= lo_row):
                    errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")
                if torch.isnan(out.float()).any():
                    errors.append(f"{tag}: NaN")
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
                errors.append(f"rank {rank}: fp4_dispatch graph replay {seed} differs from eager")
    finally:
        MlirCompiler.compile = orig


# hints above FP4_DISPATCH_HINT: the 128-row tier (uniform, all-to-rank-0, skewed 1024, just above 512 with nearly idle
# ranks) and the 64-row tier (uniform 432, all-to-rank-0 300, just above the bound with idle ranks); the ranks' own
# counts (no hint: MXFP8 rows), and hints at and below the bound
FP4_CASES = [("uniform", [768] * WORLD, True), ("hot", [600, 0, 5, 300, 64, 1, 128, 33], True),
             ("skew", [1024] * WORLD, True), ("uniform", [513, 3, 470, 0, 449, 500, 17, 96], True),
             ("uniform", [432] * WORLD, True), ("hot", [300, 0, 5, 161, 64, 1, 128, 33], True),
             ("skew", [161, 3, 40, 0, 100, 12, 17, 96], True),
             ("uniform", [700, 513, 1, 0, 520, 900, 17, 96], False),
             ("uniform", [160, 3, 47, 0, 100, 12, 17, 96], True), ("skew", [96] * WORLD, True)]
FP4_GRAPH = [768, 600, 0, 7, 200, 48, 513, 96]


def test_ranks8_fp4_dispatch_shared_expert():
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES, FP4_GRAPH, True, False, timeout=1800)


def test_ranks8_fp4_dispatch_fp8_return():
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES, FP4_GRAPH, True, True, timeout=1800)


def test_ranks8_fp4_dispatch_bf16():
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES[:7] + FP4_CASES[8:], FP4_GRAPH, False, False, timeout=1800)


def test_ranks8_fp4_dispatch_64_row_graph():
    # a graph of the 64-row tier with MXFP4 rows (the group's hint 384)
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES[4:5], [384, 300, 0, 7, 200, 48, 161, 96], True, False, timeout=1800)


def test_ranks8_fp4_gemm2_fp8_return():
    # the served decode path: shared expert, MXFP8 return, MXFP4 rows and the FP4 x FP4 GEMM2
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES, FP4_GRAPH, True, True, True, timeout=1800)


def test_ranks8_fp4_gemm2_bf16():
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES[:7] + FP4_CASES[8:], FP4_GRAPH, False, False, True, timeout=1800)


def test_ranks8_fp4_gemm2_64_row_graph():
    run_on_8_gpus(fp4_dispatch_worker, FP4_CASES[4:5], [384, 300, 0, 7, 200, 48, 161, 96], True, False, True,
                  timeout=1800)


def options_worker(rank, errors, cases, graph_counts, served):
    """``ExpertParallel(reg_epilogue=True, record_decode=True)`` bit for bit against the same pool with both off and
    with only the odd ranks using them (``served``: the shared expert, MXFP8 return, MXFP4 rows and FP4 x FP4 GEMM2,
    the shared split, early claims and mixed blocks, MXFP8 rows; else MXFP4 rows from MXFP8 and bf16 rows; the options
    apply in the calls with MXFP4 rows), also a graph replay with new inputs; nothing compiles after the warm-up."""
    from flydsl.compiler.jit_function import MlirCompiler

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev) if served else None
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, shared_expert=served, fp8_return=served,
                        fp4_dispatch=True, fp4_gemm2=served, reg_epilogue=True, record_decode=True,
                        shared_split=served, early_claims=served, mixed_blocks=served)

    def options(on):
        ep.reg_epilogue = ep.record_decode = on

    for on in (False, True):
        options(on)
        ep.warm_up(w)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for ci, (kind, counts, hinted) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 47 * ci + rank, dev, epr)
            x, codes, scales = wl.make_tokens(max(m, 1), 83 * ci + rank, dev)
            ids, tw, x, codes, scales = ids[:m], tw[:m], x[:m], codes[:m], scales[:m]
            hint = max(counts) if hinted else None
            for bf16 in (False,) if served else (False, True):
                args = (x, None) if bf16 else (codes, scales)
                outs = []
                for on in (False, True, rank % 2 == 1):
                    options(on)
                    outs.append(ep(*args, w, tw, ids, rows_hint=hint))
                torch.cuda.synchronize()
                tag = f"rank {rank} options case {ci} {kind} counts {counts} hint {hint} {'bf16' if bf16 else 'mxfp8'}"
                if not torch.equal(outs[1], outs[0]):
                    errors.append(f"{tag}: differs from the default")
                if not torch.equal(outs[2], outs[0]):
                    errors.append(f"{tag}: odd ranks only: differs from the default")
        m = graph_counts[rank]
        hint = max(graph_counts)
        sids, stw = wl.make_routes(max(m, 1), WORLD, "uniform", 9 + rank, dev, epr)
        _, sc, ss = wl.make_tokens(max(m, 1), 5 + rank, dev)
        sids, stw, sc, ss = sids[:m], stw[:m], sc[:m], ss[:m]
        options(True)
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
            options(False)
            eager = ep(sc, ss, w, stw, sids, rows_hint=hint)
            torch.cuda.synchronize()
            options(True)
            if not torch.equal(gout, eager):
                errors.append(f"rank {rank}: options graph replay {seed} differs from the default eager run")
    finally:
        MlirCompiler.compile = orig


def test_ranks8_reg_epilogue_record_decode():
    # the served decode path
    run_on_8_gpus(options_worker, FP4_CASES, FP4_GRAPH, True, timeout=1800)


def test_ranks8_record_decode_bf16():
    run_on_8_gpus(options_worker, FP4_CASES[:7] + FP4_CASES[8:], FP4_GRAPH, False, timeout=1800)


def threshold_worker(rank, errors, cases, name, keyword, options):
    """``host.<name>`` as it is against ``host.<name>`` above every sized token count, bit for bit (``options``:
    ``ExpertParallel`` keywords; MXFP8 rows, the group's largest count as the hint): the threshold only reorders work
    or regroups rows (the same records, each row's K order and the combine's slot order). The recorded
    ``compile_fused`` keywords must show ``keyword`` on, then off, in every case."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev) if options.get("shared_expert") else None
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, **options)
    orig_compile, orig_value = host.compile_fused, getattr(host, name)
    seen = []

    def recording(**kw):
        seen.append(bool(kw.get(keyword)))
        return orig_compile(**kw)

    host.compile_fused = recording
    try:
        for ci, (kind, counts) in enumerate(cases):
            m, hint = counts[rank], max(counts)
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 47 * ci + rank, dev, epr)
            _, codes, scales = wl.make_tokens(max(m, 1), 83 * ci + rank, dev)
            ids, tw, codes, scales = ids[:m], tw[:m], codes[:m], scales[:m]
            outs = []
            for value in (orig_value, host.MAX_TOKENS + 1):
                setattr(host, name, value)
                outs.append(ep(codes, scales, w, tw, ids, rows_hint=hint).clone())
            torch.cuda.synchronize()
            tag = f"rank {rank} {name} case {ci} {kind} counts {counts}"
            if seen[-2:] != [True, False]:
                errors.append(f"{tag}: compile_fused {keyword} {seen[-2:]}, want [True, False]")
            if not torch.equal(outs[0], outs[1]):
                errors.append(f"{tag}: differs from the call without it")
    finally:
        host.compile_fused = orig_compile
        setattr(host, name, orig_value)


def test_ranks8_mixed_blocks_bitwise():
    # 64-row calls sized for 511-512 tokens on every rank (several 64-row blocks per hot expert), with the shared
    # expert, also with the MXFP8 return (test_ranks8_fp4_dispatch_fp8_return checks those unmixed calls against the
    # reference)
    cases = [("skew", [432] * WORLD), ("hot", [511, 0, 5, 300, 64, 1, 128, 33]), ("uniform", [512] * WORLD)]
    for f8 in (False, True):
        run_on_8_gpus(threshold_worker, cases, "MIX_FROM", "mix",
                      {"shared_expert": True, "fp4_dispatch": True, "mixed_blocks": True, "fp8_return": f8},
                      timeout=1800)


TILE_MAJOR_CASES = [("skew", [600] * WORLD), ("hot", [600, 0, 5, 300, 64, 1, 128, 33]), ("skew", [1024] * WORLD)]


def test_ranks8_tile_major_bitwise():
    # tile-major against block-major XCD runs (TILE_MAJOR_FROM above every sized count): the default pool (MXFP8 rows,
    # bf16 return) in the 128-row tier
    run_on_8_gpus(threshold_worker, TILE_MAJOR_CASES, "TILE_MAJOR_FROM", "tile_major", {}, timeout=1800)


def test_ranks8_tile_major_bitwise_served():
    # the same with the shared expert, the MXFP8 return (the 128-row tier's late retire), MXFP4 rows and fp4_gemm2
    served = {"shared_expert": True, "fp8_return": True, "fp4_dispatch": True, "fp4_gemm2": True}
    run_on_8_gpus(threshold_worker, TILE_MAJOR_CASES, "TILE_MAJOR_FROM", "tile_major", served, timeout=1800)


def _seed_epoch(ep, calls):
    """Leave a fresh pool as ``calls`` earlier calls would have: the local epoch, and this rank's arrival and finish
    words of every source rank (every rank seeds its own words, between barriers)."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host, kernel

    torch.cuda.synchronize()
    dist.barrier()
    v = calls % 2**32
    word = torch.tensor([v - 2**32 if v >= 2**31 else v], dtype=torch.int32, device=ep.device)
    ep.loc[kernel.LOC_EP] = word[0]
    hip = host._hip()
    hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for base in (kernel.CTL_ARRIVE, kernel.CTL_FIN):
        for src in range(ep.world):
            assert hip.hipMemcpy(ep.ctl_addrs[ep.rank] + base + 64 * src, word.data_ptr(), 4, 3) == 0
    torch.cuda.synchronize()
    dist.barrier()


def epoch_wrap_worker(rank, errors, seeds, cases, options):
    """The epoch near ``2^31`` and ``2^32``: a fresh pool (no warm-up, so no rank wrote its MXFP8-return word yet),
    seeded to two calls before each seed, then calls across it; each case gives whether the call returns MXFP8 (a rank
    below the 128-row tier never writes its word: the call must return bf16). Against the contract; two runs bit for
    bit."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    w = ExpertWeights.from_row_major(*raws[rank])
    for seed in seeds:
        ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, **options)
        _seed_epoch(ep, seed - 2)
        for ci, (kind, counts, hinted, f8) in enumerate(cases):
            m = counts[rank]
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 53 * ci + rank, dev, epr)
            _, codes, scales = wl.make_tokens(max(m, 1), 59 * ci + rank, dev)
            ids, tw, codes, scales = ids[:m], tw[:m], codes[:m], scales[:m]
            hint = max(counts) if hinted else None
            a4 = bool(options.get("fp4_dispatch")) and host._fp4_call(hint)
            out = ep(codes, scales, w, tw, ids, rows_hint=hint)
            again = ep(codes, scales, w, tw, ids, rows_hint=hint)
            torch.cuda.synchronize()
            tag = f"rank {rank} epoch {seed} case {ci} {kind} counts {counts}"
            if not torch.equal(out, again):
                errors.append(f"{tag}: two runs differ")
            k = min(m, CHECKED)
            if not k:
                continue
            sel = torch.cat([torch.arange(k), torch.arange(max(k, m - k), m)]).to(dev)
            kw = {"mxfp4_dispatch": True} if a4 else {}
            want = ref.ep_reference(codes[sel], scales[sel], raws, tw[sel], ids[sel], None, mxfp8_return=f8, **kw)
            cos, row = _cos(out[sel], want)
            lo, lo_row = (0.99995, 0.9995) if f8 else (0.99999, 0.9999)
            if not (cos >= lo and row >= lo_row):
                errors.append(f"{tag}: cosine {cos:.7f}, worst row {row:.6f}")


# rank 7 below the 128-row tier (never writes its MXFP8-return word: bf16 return), then every rank in the 128-row tier
# (MXFP8 return); each case makes two calls, so the calls run at the seed - 2 .. seed + 3
EPOCH_CASES = [("uniform", [768] * 7 + [10], False, False), ("skew", [768] * WORLD, True, True),
               ("uniform", [700] * 7 + [3], False, False)]


def test_ranks8_fp8_return_epoch_wrap():
    run_on_8_gpus(epoch_wrap_worker, (2**31, 2**32), EPOCH_CASES, {"fp8_return": True}, timeout=1800)


def test_ranks8_fp4_dispatch_epoch_wrap():
    # the same with fp4_dispatch: every rank's MXFP4 call stores its tag into CTL_RF4, so a call across the wrap must
    # not trap and must match the MXFP4 contract
    run_on_8_gpus(epoch_wrap_worker, (2**31, 2**32), EPOCH_CASES, {"fp8_return": True, "fp4_dispatch": True},
                  timeout=1800)


def option_bitwise_worker(rank, errors, cases, attr, keyword, options):
    """``ExpertParallel.<attr>`` off and on, bit for bit (``options``: the pool's keywords; MXFP8 rows, the group's
    largest count as the hint): the option only reorders work. The recorded ``compile_fused`` keywords must show
    ``keyword`` off, then on, in every case."""
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host

    dev = torch.device("cuda", torch.cuda.current_device())
    epr = 49
    raws = [wl.make_experts(100 + r, dev, epr) for r in range(WORLD)]
    shared = wl.make_fp8_shared(500 + rank, dev) if options.get("shared_expert") else None
    w = ExpertWeights.from_row_major(*raws[rank], shared_expert=shared)
    ep = ExpertParallel(rank, WORLD, dist.group.WORLD, dev, epr=epr, **options)
    orig_compile = host.compile_fused
    seen = []

    def recording(**kw):
        seen.append(bool(kw.get(keyword)))
        return orig_compile(**kw)

    host.compile_fused = recording
    try:
        for ci, (kind, counts) in enumerate(cases):
            m, hint = counts[rank], max(counts)
            ids, tw = wl.make_routes(max(m, 1), WORLD, kind, 61 * ci + rank, dev, epr)
            _, codes, scales = wl.make_tokens(max(m, 1), 67 * ci + rank, dev)
            ids, tw, codes, scales = ids[:m], tw[:m], codes[:m], scales[:m]
            outs = []
            for on in (False, True):
                setattr(ep, attr, on)
                outs.append(ep(codes, scales, w, tw, ids, rows_hint=hint).clone())
            torch.cuda.synchronize()
            tag = f"rank {rank} {attr} case {ci} {kind} counts {counts}"
            if seen[-2:] != [False, True]:
                errors.append(f"{tag}: compile_fused {keyword} {seen[-2:]}, want [False, True]")
            if not torch.equal(outs[0], outs[1]):
                errors.append(f"{tag}: differs from the call without it")
    finally:
        host.compile_fused = orig_compile


# 64-row calls on every rank (sized 480-512, an idle rank sized by the hint)
EARLY_CLAIM_CASES = [("skew", [432] * WORLD), ("hot", [300, 0, 5, 161, 64, 1, 128, 33]), ("uniform", [240] * WORLD)]


def test_ranks8_early_claims_bitwise():
    # the 64-row tier with and without early_claims (only the order of an expert's records changes), on the default
    # pool and with the shared expert and MXFP4 rows
    run_on_8_gpus(option_bitwise_worker, EARLY_CLAIM_CASES, "early_claims", "early_claims", {}, timeout=1800)
    run_on_8_gpus(option_bitwise_worker, EARLY_CLAIM_CASES, "early_claims", "early_claims",
                  {"shared_expert": True, "fp4_dispatch": True}, timeout=1800)

