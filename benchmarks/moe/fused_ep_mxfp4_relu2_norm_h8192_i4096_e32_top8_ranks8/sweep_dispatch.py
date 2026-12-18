# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sweep the fused EP tile config per token count on 8 GPUs (``torchrun --nproc-per-node 8``): every candidate of
the count's group, uniform and Zipf 1.2 routing, graph replay of ``--ninputs`` distinct calls, us per call = max over
the ranks; prints the fastest configs per count and route. One config at a time for every rank (every
``host.DISPATCH`` tier set to it); a candidate the kernel rejects is skipped on every rank."""
import argparse
import json
import os

import torch
import torch.distributed as dist

from benchmarks.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.benchmark_experts import (
    EPS, barrier, make_inputs, make_norm_scale, make_weights, timed)

# (bm, GEMM1 K-waves, GEMM1 prefetch, ni, GEMM1 ring, GEMM2 columns, GEMM2 prefetch, GEMM2 ring, hot, waves, nw)
SMALL = (
    (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 256),
    (16, 4, 3, 4, 0, 256, 4, 0, False, 4, 256),
    (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512),
    (16, 4, 3, 2, 0, 128, 4, 0, False, 4, 256),
    (16, 4, 3, 4, 0, 128, 4, 0, False, 4, 512),
    (16, 2, 3, 2, 0, 256, 4, 0, False, 4, 256),
    (16, 4, 2, 2, 0, 256, 3, 0, False, 4, 256),
    (16, 4, 3, 2, 0, 256, 4, 0, True, 4, 256),
    (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256),
)
MID = (
    (16, 4, 3, 2, 0, 256, 4, 0, False, 4, 512),
    (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256),
    (32, 1, 3, 2, 3, 256, 4, 3, True, 4, 256),
    (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 512),
    (32, 1, 3, 4, 3, 128, 4, 3, True, 4, 256),
    (32, 1, 3, 4, 3, 256, 4, 3, False, 4, 256),
    (32, 2, 3, 2, 0, 256, 4, 0, True, 4, 256),
    (64, 1, 2, 2, 4, 256, 3, 6, True, 8, 256),
)
LARGE = (
    (32, 1, 3, 4, 3, 256, 4, 3, True, 4, 256),
    (64, 1, 2, 2, 4, 256, 3, 6, True, 8, 256),
    (64, 1, 3, 2, 3, 256, 3, 4, True, 8, 256),
    (64, 1, 2, 4, 4, 256, 3, 6, True, 8, 256),
    (64, 1, 2, 2, 4, 512, 3, 6, True, 8, 256),
    (64, 1, 2, 2, 4, 256, 3, 6, True, 8, 512),
    (128, 1, 2, 2, 3, 256, 3, 3, True, 8, 256),
    (128, 1, 2, 2, 3, 512, 2, 3, True, 8, 256),
    (128, 1, 2, 4, 3, 256, 3, 3, True, 8, 256),
)


def candidates(t):
    return SMALL if t <= 8 else MID if t <= 72 else LARGE if t > 144 else MID + LARGE[1:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # DP8 + DSpark k=8 decode: 9 rows per sequence, 1 / 2 / ... / 64 sequences per rank
    p.add_argument("--tokens", default="1,9,18,36,72,144,288,576,1024")
    p.add_argument("--routes", default="uniform,zipf")
    p.add_argument("--ninputs", type=int, default=10)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", default="")
    a = p.parse_args()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import ExpertParallel, host

    w = make_weights(rank, dev)
    ns = make_norm_scale(world, dev)
    ep = ExpertParallel(rank, world, dist.group.WORLD, dev)
    bounds = [b for b, _ in host.DISPATCH]  # host.sized_tokens reads the tier bounds
    results = []
    for t in [int(v) for v in a.tokens.split(",")]:
        for route in a.routes.split(","):
            xs, ws, ids = make_inputs(t, route, rank, world, dev, a.ninputs, 5000)
            rows = []
            for cfg in candidates(t):
                host.DISPATCH = tuple((b, cfg) for b in bounds)
                ok = torch.ones(1)
                try:
                    barrier()
                    ep(xs[0], None, w, ws[0], ids[0], ns, EPS)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001 - a combination the kernel rejects (before any launch)
                    ok.zero_()
                    if rank == 0:
                        print(f"  T={t} {cfg}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if not ok.item():
                    continue
                gs = []
                for i in range(a.ninputs):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=torch.cuda.Stream()):
                        ep(xs[i], None, w, ws[i], ids[i], ns, EPS)
                    gs.append(g)
                barrier()
                for g in gs:
                    g.replay()
                us = min(timed(gs, a.reps, dev, world, 1)[0] for _ in range(2))
                rows.append((us, cfg))
                del gs
            rows.sort()
            if rank == 0:
                best = "  ".join(f"{u:.1f} {list(c)}" for u, c in rows[:3])
                print(f"T={t:5d} {route:8s} best: {best}", flush=True)
                results.append({"tokens": t, "route": route, "rows": [[u, list(c)] for u, c in rows]})
    if rank == 0 and a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)
    barrier()
    os._exit(0)  # skip the process-group teardown


if __name__ == "__main__":
    main()
