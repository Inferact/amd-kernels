# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sweep the tile config of each token count (``host.DISPATCH`` entries) under one TP8 + EP8 rank's routing; prints
the fastest config per count. Graph replay, median us per call."""
import argparse

import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, mxfp4_experts

from benchmarks.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.benchmark_experts import H, replay_us, routes
from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import EPS, make_experts, make_norm_scale

# (bm, GEMM1 K-waves, GEMM1 prefetch, ni, GEMM1 ring, GEMM2 columns, GEMM2 prefetch, GEMM2 ring, hot, waves, cw)
CANDIDATES = (
    (16, 4, 3, 2, 0, 256, 4, 0, 1, 4, 1),
    (16, 4, 3, 2, 0, 128, 4, 0, 1, 4, 1),
    (16, 2, 3, 2, 0, 256, 4, 0, 1, 4, 1),
    (16, 4, 3, 4, 0, 256, 4, 0, 1, 4, 1),
    (16, 4, 3, 2, 0, 256, 4, 0, 3, 4, 1),
    (16, 4, 2, 2, 0, 256, 3, 0, 0, 4, 1),
    (32, 1, 3, 2, 3, 256, 4, 3, 3, 4, 1),
    (32, 1, 3, 2, 3, 256, 4, 3, 1, 4, 1),
    (32, 2, 3, 2, 0, 256, 4, 0, 1, 4, 1),
    (32, 1, 3, 4, 3, 256, 4, 3, 3, 4, 1),
    (64, 1, 2, 2, 4, 256, 3, 6, 1, 8, 1),
    (64, 1, 3, 2, 3, 256, 3, 4, 3, 8, 1),
    (128, 1, 2, 2, 3, 512, 2, 3, 1, 8, 1),
    (16, 4, 3, 2, 0, 128, 4, 0, 3, 4, 1),
    (16, 4, 4, 2, 0, 128, 4, 0, 1, 4, 1),
    (16, 4, 3, 2, 0, 128, 6, 0, 1, 4, 1),
    (16, 2, 3, 2, 0, 128, 4, 0, 1, 4, 1),
    (16, 1, 3, 2, 0, 128, 4, 0, 1, 4, 1),
    (16, 4, 3, 4, 0, 128, 4, 0, 1, 4, 1),
    (16, 4, 3, 2, 0, 128, 4, 0, 0, 4, 1),
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="9,18,36,72,144,288,576,1024")
    p.add_argument("--dist", default="uniform")
    p.add_argument("--reps", type=int, default=30)
    a = p.parse_args()
    raw = make_experts()
    w = ExpertWeights.from_row_major(*raw)
    del raw
    ns = make_norm_scale()
    for n in [int(t) for t in a.tokens.split(",")]:
        g = torch.Generator(device="cuda").manual_seed(n)
        x = torch.randn((n, H), device="cuda", generator=g).bfloat16()
        _, local, wt = routes(n, a.dist, n)
        results = []
        for cfg in CANDIDATES:
            cw = max(cfg[10], -(-n // 256))
            cfg = cfg[:10] + (cw,)
            host.DISPATCH = ((host.MAX_TOKENS, cfg),)
            try:
                results.append((replay_us(lambda: mxfp4_experts(x, None, w, wt, local, ns, EPS), a.reps), cfg))
            except Exception as e:  # noqa: BLE001 - an invalid combination is skipped
                print(f"  T={n} {cfg}: {type(e).__name__}: {str(e)[:100]}", flush=True)
        results.sort()
        best = ", ".join(f"{t:.1f} {c}" for t, c in results[:3])
        print(f"T={n:5d} best: {best}", flush=True)


if __name__ == "__main__":
    main()
