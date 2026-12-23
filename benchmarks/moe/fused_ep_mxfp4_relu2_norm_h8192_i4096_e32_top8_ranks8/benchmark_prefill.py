# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Two fused EP chunks versus a single launch on the same bf16 rows and routes.

PYTHONPATH=. TORCH_NCCL_BLOCKING_WAIT=1 torchrun --nproc-per-node 8 \
    benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_prefill.py
Each sample times the full local output, then takes the maximum over ranks before computing p50 and p95.
"""
import argparse
import json
import os

import torch
import torch.distributed as dist

from benchmarks.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.benchmark_experts import (
    EPR,
    EPS,
    barrier,
    make_inputs,
    make_norm_scale,
    make_weights,
)


def measure(calls, reps, group, dev):
    fence = torch.zeros(1, device=dev)
    events = [[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for _ in range(reps)] for _ in calls]
    for row in events:
        for start, end in row:
            start.record()
            end.record()
    for _ in range(8):
        for call in calls:
            call()
    barrier()
    for j in range(reps):
        for i in ((0, 1) if j % 2 == 0 else (1, 0)):
            start, end = events[i][j]
            dist.all_reduce(fence, group=group)  # order the streams across ranks outside the timed interval
            start.record()
            calls[i]()
            end.record()
    torch.cuda.synchronize()
    times = torch.tensor([[a.elapsed_time(b) * 1000 for a, b in row] for row in events])
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    quantiles = torch.quantile(times, torch.tensor([0.5, 0.95]), dim=1).tolist()
    return {p: {"split_us": a, "single_us": b, "speedup": a / b}
            for p, (a, b) in zip(("p50", "p95"), quantiles, strict=True)}


def compare(handles, w, ns, inputs, group, reps, case):
    x, tw, ids = inputs[0]
    outputs = [torch.empty_like(x) for _ in handles]

    def run(i):
        step = (1024, 2048)[i]
        for start in range(0, x.shape[0], step):
            rows = slice(start, start + step)
            handles[i](x[rows], None, w, tw[rows], ids[rows], ns, EPS, out=outputs[i][rows])

    graphs = [torch.cuda.CUDAGraph() for _ in handles]
    for i, graph in enumerate(graphs):
        run(i)
        barrier()
        with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
            run(i)
    for dst, src in zip(inputs[0], inputs[1], strict=True):
        dst.copy_(src)
    for i, out in enumerate(outputs):
        out.fill_(float("nan"))
        run(i)
    expected = outputs[0].clone()
    ok = torch.isfinite(expected).all() & (outputs[1].view(torch.uint8) == expected.view(torch.uint8)).all()
    for out, graph in zip(outputs, graphs, strict=True):
        out.fill_(float("nan"))
        graph.replay()
        ok &= (out.view(torch.uint8) == expected.view(torch.uint8)).all()
    valid = ok.int().cpu()
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        raise AssertionError(f"eager or graph output mismatch: {case}")

    for mode, calls in (("eager", (lambda: run(0), lambda: run(1))), ("graph", [g.replay for g in graphs])):
        stats = measure(calls, reps, group, x.device)
        if dist.get_rank() == 0:
            print(json.dumps({**case, "mode": mode, **stats}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1088, 1536, 2048], help="rows per rank")
    parser.add_argument("--routes", nargs="+", choices=["uniform", "zipf", "hot"], default=["uniform", "zipf"])
    parser.add_argument("--reps", type=int, default=100)
    args = parser.parse_args()
    if any(not 1024 + 48 < m <= 2048 for m in args.tokens):
        parser.error("require 1073..2048 rows per rank so both chunks use the same GEMM reduction tree")
    if args.reps < 2 or args.reps % 2:
        parser.error("use a positive even sample count to balance launch order")

    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import (
        ExpertParallel,
    )

    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 8:
        raise ValueError("requires eight ranks on one host")
    group = dist.new_group(backend="nccl")
    split = ExpertParallel(rank, world, dist.group.WORLD, dev, epr=EPR)
    single = ExpertParallel(rank, world, dist.group.WORLD, dev, epr=EPR, max_tokens=2048)
    ns = make_norm_scale(world, dev)
    for layout in (False, True):
        w = make_weights(rank, dev, layout)
        for m in args.tokens:
            for route in args.routes:
                inputs = list(zip(*make_inputs(m, route, rank, world, dev, 2, 5000), strict=True))
                case = {"rows_per_rank": m, "total_rows": m * world, "route": route, "w2_rows": layout}
                compare((split, single), w, ns, inputs, group, args.reps, case)
    barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
