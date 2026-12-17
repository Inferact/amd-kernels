# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Tensor-parallel fused MoE (``relu2_norm_tensor_parallel``): the sort launch and the fused launch, graph replay on 4 /
8 GPUs (one process per GPU, ``torchrun``).

``torchrun --nproc-per-node 8 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_tp_fused.py``.
Per row count: ``--layers`` calls on distinct weights (each rank's slice of 256 experts, 1 GB per layer at TP8, so the
weights stream from HBM) and uniform routes in one CUDA graph, replayed ``--reps`` times; us per layer = the median
replay / layers, max over the ranks. ``--shared``: with the shared expert's normed term.
"""
import argparse
import json
import os
import statistics as st

import torch
import torch.distributed as dist

E, TOPK, H, I = 256, 8, 8192, 4096
EPS = 1e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,7,14,21,28,42,56,64")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("gloo")
    from amd_kernels.moe import prepare_relu2_norm_tensor_parallel

    tp = prepare_relu2_norm_tensor_parallel(rank, world, dist.group.WORLD, dev, hidden=H, inter=I, top_k=TOPK)
    assert not isinstance(tp, str), tp
    g = torch.Generator(device=dev).manual_seed(9000 + rank)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    layers = [(rnd(0, 256, (E, I // world, H // 2)), rnd(115, 121, (E, I // world, H // 32)),
               rnd(0, 256, (E, H // world, I // 2)), rnd(113, 119, (E, H // world, I // 32)))
              for _ in range(a.layers)]
    ns = torch.rand((E, H), device=dev, generator=torch.Generator(device=dev).manual_seed(4242)) * 2 + 0.1
    sscale = torch.ones(H, device=dev)
    tp.warm_up(*layers[0], ns, shared_scale=sscale)
    res = {}
    for m in [int(r) for r in a.rows.split(",")]:
        gs = torch.Generator(device=dev).manual_seed(7 + m)  # the same tokens and routes on every rank
        codes = torch.randint(0, 256, (m, H), dtype=torch.uint8, device=dev, generator=gs)
        scales = torch.randint(118, 124, (m, H // 32), dtype=torch.uint8, device=dev, generator=gs)
        ids = torch.stack([torch.randperm(E, device=dev, generator=gs)[:TOPK] for _ in range(m)]).int()
        tw = torch.rand((m, TOPK), device=dev, generator=gs)
        sh = torch.zeros((m, H // world), dtype=torch.bfloat16, device=dev) if a.shared else None
        kw = dict(shared=sh, shared_scale=sscale) if a.shared else {}
        tp(codes, scales, *layers[0], tw, ids, ns, EPS, **kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for w in layers:
                tp(codes, scales, *w, tw, ids, ns, EPS, **kw)
        times = []
        for _ in range(a.reps):
            dist.barrier()
            t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0.record()
            graph.replay()
            t1.record()
            torch.cuda.synchronize()
            times.append(t0.elapsed_time(t1) * 1000 / a.layers)
        us = torch.tensor([st.median(times)], dtype=torch.float64)
        dist.all_reduce(us, op=dist.ReduceOp.MAX)
        res[m] = us.item()
        assert tp.errors() == 0, tp.errors()
    if rank == 0:
        print(f"TP{world}{' shared' if a.shared else ''}: " + ", ".join(f"T {m} {us:.1f} us" for m, us in res.items()))
        if a.json:
            json.dump({"world": world, "shared": a.shared, "us_per_layer": res}, open(a.json, "w"))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
