# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank contract at the served row counts, with and without the shared expert: eager and graph calls, replayed
inputs, determinism, rank skew, alternating variants."""
import torch
import torch.distributed as dist
from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import ErgoBoundaryComm
from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.reference import (
    boundary_reference,
    reduce_reference,
)

from tests.multi_gpu import run_on_gpus
from tests.multi_gpu8 import run_on_8_gpus
from tests.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.workload import EPS, SERVED_ROWS, make


def bits(t):
    return t.contiguous().view(torch.uint8)


def check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, tag):
    b = reduce_reference(parts)
    s = reduce_reference(shared) if with_shared else None
    res, y = boundary_reference(b, residual, pw, bc, rc, nw, EPS, s, ss if with_shared else None)
    # the branch is a rounded bf16 value: where kernel and reference round the shared term one ulp apart, the branch
    # term ``branch_coef * post`` of the residual moves by up to one bf16 ulp (2^-7) of itself
    branch_term = (res - rc.double() * residual.double()).abs()
    err = (rout.double() - res).abs()
    tol = 2.0**-8 * res.abs() + 2.0**-7 * branch_term + 1e-6 * res.abs().amax(-1, keepdim=True)
    assert bool((err <= tol).all()), ("residual", tag, float(err.max()), float((err / tol).max()))
    gain = torch.where(res != 0, (y / res).abs(), torch.zeros_like(y))  # rstd * next_weight per element
    err = (nxt.double() - y).abs()
    tol = 2.0**-7 * y.abs() + 2.0**-7 * branch_term * gain + 1e-5 * y.abs().amax(-1, keepdim=True)
    assert bool((err <= tol).all()), ("next", tag, float(err.max()), float((err / tol).max()))
    cos = torch.nn.functional.cosine_similarity(nxt.double(), y, dim=1)
    assert float(cos.min()) >= 0.99999, ("cos", tag, float(cos.min()))


def worker(rank, errors):
    dev = torch.device("cuda", rank)
    c = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    for m in SERVED_ROWS:
        for with_shared in (False, True):
            parts, shared, residual, pw, bc, rc, nw, ss = make(m, m * 2 + with_shared, dev, dist.get_world_size())

            def call(x, sh):
                return c.allreduce_residual_norm(x, residual, pw, bc, rc, nw, EPS, sh if with_shared else None,
                                                 ss if with_shared else None)

            rout, nxt = call(parts[rank], shared[rank])
            torch.cuda.synchronize()
            tag = (m, with_shared)
            check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, ("eager",) + tag)
            again = call(parts[rank], shared[rank])
            torch.cuda.synchronize()
            assert torch.equal(bits(again[1]), bits(nxt)) and torch.equal(bits(again[0]), bits(rout)), ("repeat",) + tag
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                grout, gnxt = call(parts[rank], shared[rank])
            for it in range(3):
                gnxt.view(torch.uint8).fill_(255)
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(bits(gnxt), bits(nxt)) and torch.equal(bits(grout), bits(rout)), ("replay", it) + tag
            for x in parts + shared:
                x.neg_()
            g.replay()
            torch.cuda.synchronize()
            check(grout, gnxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, ("changed",) + tag)
        if rank == 0:
            print("contract PASS rows", m, flush=True)
    c.close()


def test_allreduce_contract():
    run_on_8_gpus(worker, timeout=900)


def test_allreduce_contract_ranks4():
    run_on_gpus(worker, world=4, timeout=900)


def worker_skew(rank, errors):
    """Calls queued back to back, variants alternating, a different rank delayed before each, rows changing: the
    parity sets and the per-row counters stay in step; every output is checked after the whole sequence."""
    dev = torch.device("cuda", rank)
    c = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    history = []
    rows = (9, 1, 72, 576, 18, 144, 36, 1024)
    for call in range(48):
        m = rows[call % len(rows)]
        with_shared = call % 3 != 0
        parts, shared, residual, pw, bc, rc, nw, ss = make(m, 5000 + call, dev)
        if rank == call % 8:
            torch.cuda._sleep(3_000_000)
        rout, nxt = c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS,
                                              shared[rank] if with_shared else None, ss if with_shared else None)
        history.append((rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, m))
    torch.cuda.synchronize()
    for i, (rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, m) in enumerate(history):
        check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, ("skew", i, m))
    c.close()


def test_rank_skew_and_variants():
    run_on_8_gpus(worker_skew, timeout=600)
