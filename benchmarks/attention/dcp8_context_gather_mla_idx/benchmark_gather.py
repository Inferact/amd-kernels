# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Time the installed production gather; run each pinned source with the same fixture."""

import argparse
import json
import statistics

import torch
import torch.distributed as dist

from tests.attention.dcp8_context_gather_mla_idx.test_gather import worker
from tests.multi_gpu8 import run_on_8_gpus


def compare(rank, errors, comm, args, lengths, queries, tables, dst, expected):
    bad = torch.tensor([int(bool(errors))])
    dist.all_reduce(bad)
    if bad.item():
        return
    for _ in range(3):
        comm.gather(**args)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            comm.gather(**args)
    samples = []
    for _ in range(20):
        dist.barrier()
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 100)
    gathered = [None] * 8
    dist.all_gather_object(gathered, samples)
    if rank == 0:
        values = sorted(max(x[i] for x in gathered) for i in range(20))
        print(
            json.dumps(
                {
                    "lengths": lengths.tolist(),
                    "queries": queries.diff().tolist(),
                    "layout": args["mla_cache"].shape[-1],
                    "tiled_fp4": args["tiled_fp4"],
                    "samples": 20,
                    "calls_per_graph": 10,
                    "p50_us": statistics.median(values),
                    "p95_us": values[18],
                    "errors": errors,
                }
            ),
            flush=True,
        )
    del g
    torch.cuda.synchronize()
    dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--query-lengths", type=int, nargs="+")
    parser.add_argument(
        "--layout", choices=("576-linear", "656-linear", "576-fp4", "656-fp4")
    )
    options = parser.parse_args()
    if options.lengths is not None and min(options.lengths) <= 0:
        parser.error("lengths must be positive")
    if options.query_lengths is not None:
        if options.lengths is None or len(options.query_lengths) != len(
            options.lengths
        ):
            parser.error(
                "query-lengths requires one value per explicit sequence length"
            )
        if any(
            q < 0 or q > n
            for q, n in zip(options.query_lengths, options.lengths, strict=True)
        ):
            parser.error(
                "each query length must lie between zero and its sequence length"
            )
    layouts = (
        None
        if options.layout is None
        else [(int(options.layout[:3]), options.layout.endswith("fp4"))]
    )
    run_on_8_gpus(worker, compare, options.lengths, layouts, options.query_lengths)
