# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Paired graph-replay comparison with a byte-exact staged RCCL baseline."""

import argparse
import json
import statistics

import torch
import torch.distributed as dist

from benchmarks.attention.dcp8_context_gather_mla_idx.staged import StagedGather
from tests.attention.dcp8_context_gather_mla_idx.test_gather import worker
from tests.multi_gpu8 import run_on_8_gpus


def compare(rank, errors, comm, args, lengths, queries, tables, dst, expected):
    group = dist.new_group(backend="nccl")
    staged = StagedGather(rank, args, lengths, queries, tables, dst,
                          torch.full_like(comm.data, 0xA5), group)
    for _ in range(3):
        staged()
    torch.cuda.synchronize()
    if not torch.equal(staged.output.cpu(), expected):
        errors.append(f"rank {rank}: staged baseline differs from byte reference")
    staged.prepare_fused()
    staged.output.fill_(0xA5)
    for _ in range(3):
        staged.fused()
    torch.cuda.synchronize()
    if not torch.equal(staged.output.cpu(), expected):
        errors.append(f"rank {rank}: fused staging differs from byte reference")
    bad = torch.tensor([int(bool(errors))])
    dist.all_reduce(bad)
    if bad.item():
        dist.destroy_process_group(group)
        return
    functions = {"direct": lambda: comm.gather(**args), "staged": staged,
                 "fused_staged": staged.fused, "pack": staged.pack, "rccl": staged.exchange,
                 "scatter": staged.scatter, "pack_fused": staged.pack_fused,
                 "scatter_fused": staged.scatter_fused}
    graphs = {}
    for name, fn in functions.items():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(10):
                fn()
        graphs[name] = graph
    for name, output in (("direct", comm.data), ("staged", staged.output), ("fused_staged", staged.output)):
        output.fill_(0xA5)
        torch.cuda.synchronize()
        dist.barrier()
        graphs[name].replay()
        torch.cuda.synchronize()
        if not torch.equal(output.cpu(), expected):
            errors.append(f"rank {rank}: {name} graph differs from byte reference")
    bad = torch.tensor([int(bool(errors))])
    dist.all_reduce(bad)
    if bad.item():
        del graph
        graphs.clear()
        dist.destroy_process_group(group)
        return
    samples = {name: [] for name in functions}
    for iteration in range(20):
        names = list(graphs)
        if iteration % 2:
            names.reverse()
        for name in names:
            dist.barrier()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 100)
    gathered = [None] * 8
    dist.all_gather_object(gathered, samples)
    if rank == 0:
        summary = {}
        for name in functions:
            values = sorted(max(g[name][i] for g in gathered) for i in range(20))
            summary[name] = {"p50_us": statistics.median(values), "p95_us": values[18]}
        print(json.dumps({"mla_bytes": args["mla_cache"].shape[-1], "tiled_fp4": args["tiled_fp4"],
                          "lengths": lengths.tolist(), "samples": 20, "calls_per_graph": 10,
                          "staged_over_direct": summary["staged"]["p50_us"] / summary["direct"]["p50_us"],
                          "fused_staged_over_direct": summary["fused_staged"]["p50_us"] / summary["direct"]["p50_us"],
                          "latency": summary}), flush=True)
    del graph
    graphs.clear()
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group(group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--layout", choices=("576-linear", "656-linear", "576-fp4"))
    options = parser.parse_args()
    if options.lengths is not None and min(options.lengths) <= 0:
        parser.error("lengths must be positive")
    layouts = None if options.layout is None else [(int(options.layout[:3]), options.layout.endswith("fp4"))]
    run_on_8_gpus(worker, compare, options.lengths, layouts)
