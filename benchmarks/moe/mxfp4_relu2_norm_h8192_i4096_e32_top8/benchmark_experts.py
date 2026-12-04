# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of one TP8 + EP8 rank's routed experts (32 of 256 experts local, bf16 tokens, top 8), median us per
call over ``--reps`` replays."""
import argparse
import statistics

import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, mxfp4_experts

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale

H, E_LOCAL, E_GLOBAL, TOPK, RANK = 8192, 32, 256, 8, 3


def routes(n, dist, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.zeros(E_GLOBAL, device="cuda")
    if dist == "skew":
        order = torch.randperm(E_GLOBAL, device="cuda", generator=g)
        logits[order] = -torch.log(torch.arange(1, E_GLOBAL + 1, device="cuda").float())
    gumbel = -torch.log(-torch.log(torch.rand((n, E_GLOBAL), device="cuda", generator=g).clamp_min(1e-20)))
    glob = (logits + gumbel).topk(TOPK, dim=1).indices.int()
    local = glob - RANK * E_LOCAL
    local = torch.where((local >= 0) & (local < E_LOCAL), local, torch.full_like(local, -1))
    return glob, local, torch.rand((n, TOPK), device="cuda", generator=g) * 2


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
    p.add_argument("--tokens", default="1,8,64,128,256,448,1024")
    p.add_argument("--dist", default="uniform")
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    raw = make_experts()
    w = ExpertWeights.from_row_major(*raw)
    del raw
    ns = make_norm_scale()
    print(f"{'T':>5} {'us':>9}")
    for n in [int(t) for t in a.tokens.split(",")]:
        g = torch.Generator(device="cuda").manual_seed(n)
        x = torch.randn((n, H), device="cuda", generator=g).bfloat16()
        _, local, wt = routes(n, a.dist, n)
        print(f"{n:5d} {replay_us(lambda: mxfp4_experts(x, None, w, wt, local, ns, EPS), a.reps):9.1f}", flush=True)


if __name__ == "__main__":
    main()
