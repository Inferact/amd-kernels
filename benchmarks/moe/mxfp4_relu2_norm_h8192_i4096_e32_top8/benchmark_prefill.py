# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``mxfp4_experts`` at prefill token counts for one TP8 + EP8 rank (global ids, ``expert_offset``),
bf16 tokens; one layer's weights (1.14 GB) exceed the caches, so each replay streams them from HBM. Median us per call
over ``--reps`` replays."""
import argparse
import statistics

import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, mxfp4_experts

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale, make_routes


def replay_us(fn, reps):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / reps)
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="1025,2048,4096,8192,16384,32768")
    p.add_argument("--dist", default="uniform,skew")
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    w = ExpertWeights.from_row_major(*make_experts())
    ns = make_norm_scale()
    print(f"{'dist':>8} {'T':>6} {'routes':>7} {'us':>9} {'TFLOP/s':>8}")
    for dist in a.dist.split(","):
        for n in [int(t) for t in a.tokens.split(",")]:
            x = torch.randn((n, 8192), device="cuda").bfloat16()
            ids, wt = make_routes(n, dist, seed=n)
            glob = torch.where(ids >= 0, ids + 96, torch.full_like(ids, 7))
            out = torch.empty_like(x)
            routes = int((ids >= 0).sum())
            us = replay_us(lambda: mxfp4_experts(x, None, w, wt, glob, ns, EPS, out=out, expert_offset=96), a.reps)
            print(f"{dist:>8} {n:6d} {routes:7d} {us:9.1f} {4 * routes * 8192 * 4096 / us / 1e6:8.0f}", flush=True)


if __name__ == "__main__":
    main()
