# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One row count per eight-rank process set; graphs over input sets larger than the LLC, alternated rounds, MAX over
ranks, us per call (min and median of the rounds).

``PYTHONPATH=. python3 benchmarks/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8/benchmark_allreduce.py``

Baseline: AITER's custom all-reduce of the branch partial (and of the shared expert's), then vLLM's Triton
``ergo_residual_norm`` on the reduced rows; ``--shared`` times the post-FFN call (two inputs), else the post-attention
call.
"""
import argparse
import contextlib
import json
import statistics

import torch
import torch.distributed as dist

H = 8192
EPS = 1e-12


def worker(rank, errors, m, shared, rounds):
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import ErgoBoundaryComm
    from vllm.models.ergo.nvidia.ops.norm import residual_norm

    torch.manual_seed(7000 + rank)
    dev = torch.device("cuda", rank)
    ca = CustomAllreduce(group=dist.group.WORLD, device=dev, max_size=64 * 1024 * 1024)
    comm = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    set_bytes = m * H * (2 * (2 if shared else 1) + 4)
    n = max(8, min(100, int(600e6 // set_bytes)))
    bf = lambda *s: torch.randn(*s, device=dev, dtype=torch.bfloat16)  # noqa: E731
    f32 = lambda *s: torch.randn(*s, device=dev, dtype=torch.float32)  # noqa: E731
    xs = [bf(m, H) * 0.5 for _ in range(n)]
    ss = [bf(m, H) * 0.5 for _ in range(n)] if shared else [None] * n
    res = [f32(m, H) for _ in range(n)]
    pw, bc, rc, nw = 1 + 0.1 * f32(H), 0.5 + 0.1 * f32(H), 1 + 0.1 * f32(H), 1 + 0.1 * f32(H)
    sscale = 0.3 + 0.1 * f32(H) if shared else None

    def old(i):
        b = ca.custom_all_reduce(xs[i])
        s = ca.custom_all_reduce(ss[i]) if shared else None
        return residual_norm(b, res[i], pw, bc, rc, nw, EPS, shared=s, shared_scale=sscale)

    def new(i):
        return comm.allreduce_residual_norm(xs[i], res[i], pw, bc, rc, nw, EPS, ss[i], sscale)

    for fn in (old, new):
        fn(0)
    torch.cuda.synchronize()
    graphs = []
    for cm, fn in ((ca, old), (None, new)):
        g = torch.cuda.CUDAGraph()
        with (cm.capture() if cm else contextlib.nullcontext()), torch.cuda.graph(g):
            for i in range(n):
                fn(i)
        graphs.append(g)
    for g in graphs:
        g.replay()
    torch.cuda.synchronize()
    ts = [[] for _ in graphs]
    for r in range(rounds):
        for k in range(len(graphs)) if r % 2 == 0 else range(len(graphs) - 1, -1, -1):
            dist.barrier()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(10):
                graphs[k].replay()
            b.record()
            b.synchronize()
            ts[k].append(a.elapsed_time(b) * 1e3 / (10 * n))
    every = [None] * dist.get_world_size()
    dist.all_gather_object(every, ts)
    if rank == 0:
        vals = [[max(v[k][r] for v in every) for r in range(rounds)] for k in range(len(graphs))]
        med = [statistics.median(v) for v in vals]
        best = min(vals[1])
        print(json.dumps(dict(rows=m, shared=shared, sets=n, stock_us=round(med[0], 2), fused_us=round(best, 2),
                              fused_median_us=round(med[1], 2), speedup=round(med[0] / med[1], 3))), flush=True)
    comm.close()
    ca.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", type=int, default=[1, 9, 18, 36, 72, 144, 288, 576, 1024])
    p.add_argument("--shared", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--ranks", type=int, default=8, choices=(4, 8))
    a = p.parse_args()
    from tests.multi_gpu import run_on_gpus

    for m in a.rows:
        run_on_gpus(worker, m, a.shared, a.rounds, world=a.ranks)
