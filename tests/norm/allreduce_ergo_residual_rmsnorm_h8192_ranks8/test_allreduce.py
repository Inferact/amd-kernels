# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank contract at the served row counts, with and without the shared expert: eager and graph calls, replayed
inputs, determinism, rank skew, alternating variants."""
import pytest
import torch
import torch.distributed as dist
from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import ErgoBoundaryComm
from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.reference import (
    boundary_reference,
    reduce_reference,
)

from tests.multi_gpu import run_on_gpus
from tests.multi_gpu8 import run_on_8_gpus
from tests.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.workload import (
    EPS,
    H,
    PREFILL_ROWS,
    SERVED_ROWS,
    make,
    make_down,
)


def bits(t):
    return t.contiguous().view(torch.uint8)


def check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, with_shared, tag, partial_ulps=0):
    """``partial_ulps``: bf16 ulps by which each shared partial may differ from ``shared``."""
    b = reduce_reference(parts)
    s = reduce_reference(shared) if with_shared else None
    res, y = boundary_reference(b, residual, pw, bc, rc, nw, EPS, s, ss if with_shared else None)
    # the branch is a rounded bf16 value: where kernel and reference round the shared term one ulp apart, the branch
    # moves by up to one bf16 ulp (2^-7) of itself and of the shared term, so the residual by that much times
    # ``branch_coef * rstd(branch) * post_weight``
    branch_term = (res - rc.double() * residual.double()).abs()
    shared_term = torch.zeros_like(res)
    if with_shared:
        sd = s.double()
        s_n = (sd * torch.rsqrt((sd * sd).mean(-1, keepdim=True) + EPS) * ss.double()).float().bfloat16().double()
        bd = (b.double() + s_n).float().bfloat16().double()
        rstd = torch.rsqrt((bd * bd).mean(-1, keepdim=True) + EPS)
        off = partial_ulps * sum(p.double().abs() for p in shared) * torch.rsqrt((sd * sd).mean(-1, keepdim=True) + EPS)
        shared_term = (bc.double() * pw.double()).abs() * rstd * (s_n.abs() + off * ss.double().abs())
    err = (rout.double() - res).abs()
    tol = (2.0**-8 * res.abs() + 2.0**-7 * (branch_term + shared_term)
           + 1e-6 * res.abs().amax(-1, keepdim=True))
    assert bool((err <= tol).all()), ("residual", tag, float(err.max()), float((err / tol).max()))
    gain = torch.where(res != 0, (y / res).abs(), torch.zeros_like(y))  # rstd * next_weight per element
    err = (nxt.double() - y).abs()
    tol = 2.0**-7 * y.abs() + 2.0**-7 * (branch_term + shared_term) * gain + 1e-5 * y.abs().amax(-1, keepdim=True)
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
    if c.world != 8:
        width = H // c.world
        with pytest.raises(ValueError, match="8 ranks"):
            c.push_shared(torch.zeros(18, width, dtype=torch.bfloat16, device=dev),
                          torch.zeros(H, width, dtype=torch.bfloat16, device=dev))
    c.close()


def test_allreduce_contract():
    run_on_8_gpus(worker, timeout=900)


def test_allreduce_contract_ranks4():
    run_on_gpus(worker, world=4, timeout=900)


def call_variant(comm, combined, x, residual, pw, bc, rc, nw, shared, ss):
    """The kernel with the ``combined`` choice forced (the host picks it by row count)."""
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import kernel as K
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.ipc import _f32_bits, _run_compiled

    m = x.shape[0]
    rout, nxt = torch.empty_like(residual), torch.empty_like(x)
    _run_compiled(K.compile_allreduce_ergo_residual_rmsnorm(True, comm.world, combined), m, K.grid_for(m), comm.rank,
                  x.data_ptr(), shared.data_ptr(), comm.buf_table.data_ptr(), comm.counts.data_ptr(),
                  residual.data_ptr(), rout.data_ptr(), pw.data_ptr(), bc.data_ptr(), rc.data_ptr(), nw.data_ptr(),
                  ss.data_ptr(), nxt.data_ptr(), _f32_bits(EPS), torch.cuda.current_stream())
    return rout, nxt


def worker_variants(rank, errors):
    """Both shared-expert variants at every served row count and at prefill sizes, eager and replayed."""
    dev = torch.device("cuda", rank)
    c = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    for m in SERVED_ROWS + PREFILL_ROWS:
        for combined in (False, True):
            parts, shared, residual, pw, bc, rc, nw, ss = make(m, 7 * m + combined, dev, dist.get_world_size())
            rout, nxt = call_variant(c, combined, parts[rank], residual, pw, bc, rc, nw, shared[rank], ss)
            torch.cuda.synchronize()
            check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, True, ("variant", m, combined))
            if m <= 1024:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    grout, gnxt = call_variant(c, combined, parts[rank], residual, pw, bc, rc, nw, shared[rank], ss)
                for it in range(2):
                    gnxt.view(torch.uint8).fill_(255)
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(bits(gnxt), bits(nxt)) and torch.equal(bits(grout), bits(rout)), (
                        "replay", it, m, combined)
            del parts, shared
    for m in PREFILL_ROWS:
        parts, shared, residual, pw, bc, rc, nw, ss = make(m, 11 * m, dev, dist.get_world_size())
        rout, nxt = c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS)
        torch.cuda.synchronize()
        check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, False, ("prefill branch", m))
        del parts, shared
    c.close()


def test_variants_and_prefill_rows():
    run_on_8_gpus(worker_variants, timeout=900)


def worker_skew(rank, errors):
    """Calls queued back to back, variants alternating, a different rank delayed before each, rows changing: the
    parity sets and the per-row counters stay in step; every output is checked after the whole sequence."""
    dev = torch.device("cuda", rank)
    c = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    history = []
    rows = (9, 1, 72, 576, 18, 144, 36, 1024, 288, 7)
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


def worker_pushed(rank, errors):
    """``push_shared`` on a side stream, then the boundary: every tile, one and two rows a slot, against the fp64
    product. Each graph also holds a branch-only and a two-input call, so a slot's parity and its resets carry over
    between the three kinds; the inputs change between replays and a different rank is late each time."""
    dev = torch.device("cuda", rank)
    c = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    side = torch.cuda.Stream(dev)
    act, down = (x[rank] for x in make_down(18, 899, dev))
    for bad in ((act.float(), down), (act, down.float()), (act[:, :512], down), (act, down[:4096]), (act[0], down),
                (act.repeat(29, 1), down), (act[::2], down), (act, down.cpu())):
        with pytest.raises(ValueError, match="push_shared"):  # refused before anything is sent: the calls below work
            c.push_shared(*bad)
    for i, m in enumerate((18, 64, 72, 144, 145, 256, 257, 432, 512)):
        parts, shared, residual, pw, bc, rc, nw, ss = make(m, 900 + i, dev)
        acts, downs = make_down(m, 900 + i, dev)

        def calls():
            main = torch.cuda.current_stream()
            c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                pushed = c.push_shared(acts[rank], downs[rank])
            main.wait_stream(side)
            out = c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS, pushed, ss)
            return out + c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS, shared[rank], ss)

        def verify(out, tag):
            products = [(a.double() @ d.double().t()).float().bfloat16() for a, d in zip(acts, downs)]
            check(*out[:2], parts, products, residual, pw, bc, rc, nw, ss, True, ("pushed", m, tag), partial_ulps=1)
            check(*out[2:], parts, shared, residual, pw, bc, rc, nw, ss, True, ("two inputs after a push", m, tag))

        out = calls()
        torch.cuda.synchronize()
        verify(out, "eager")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = calls()
        for it in range(8):
            for a in acts:
                a.copy_(a.roll(1, 0) * 1.25)
            if rank == it:
                torch.cuda._sleep(3_000_000)
            g.replay()
            torch.cuda.synchronize()
            verify(out, it)
    c.push_shared(acts[rank], downs[rank])
    for wrong in (lambda: c.allreduce_residual_norm(parts[rank], residual, pw, bc, rc, nw, EPS),
                  lambda: c.push_shared(acts[rank], downs[rank])):
        with pytest.raises(RuntimeError, match="push_shared"):  # a push whose call has not come
            wrong()
    c.close()


def test_pushed_shared_partial():
    run_on_8_gpus(worker_pushed, timeout=900)
