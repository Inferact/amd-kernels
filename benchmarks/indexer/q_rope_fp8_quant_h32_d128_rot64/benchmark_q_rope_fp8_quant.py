# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of ``q_rope_fp8_quant`` on gfx950.

One graph holds up to 100 launches, each with its own query, positions and weights; the median of 5 x 10 replays,
us per launch.
"""

import argparse
import statistics

import torch
from amd_kernels.indexer.q_rope_fp8_quant_h32_d128_rot64 import q_rope_fp8_quant

ROWS = [16, 48, 96, 192, 384, 768]
WSCALE = 0.0883883476483184 * 32**-0.5


def timeit_graph(calls, replays=10, rounds=5, warmup=3):
    for c in calls:
        c()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for c in calls:
            c()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(rounds)]
    for _ in range(warmup):
        graph.replay()
    for start, end in events:
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) / (replays * len(calls)) for s, e in events)


def bench(n, copies, cs_bf16):
    gen = torch.Generator(device="cuda").manual_seed(n)
    cs = torch.randn((65536, 64), generator=gen, device="cuda")
    if cs_bf16:
        cs = cs.bfloat16()
    inputs = [
        (
            torch.randn((n, 32, 128), generator=gen, device="cuda").bfloat16(),
            torch.randint(0, 65536, (n,), dtype=torch.int64, generator=gen, device="cuda"),
            torch.randn((n, 32), generator=gen, device="cuda").bfloat16(),
        )
        for _ in range(copies)
    ]
    q_out = torch.empty((n, 32, 128), dtype=torch.float8_e4m3fn, device="cuda")
    w_out = torch.empty((n, 32), dtype=torch.float32, device="cuda")

    def make(i):
        q, pos, w = inputs[i]
        return lambda: q_rope_fp8_quant(q, pos, cs, w, WSCALE, 0, q_out, w_out)

    us = timeit_graph([make(i) for i in range(copies)]) * 1e3
    print(f"rows={n:4d} cs={'bf16' if cs_bf16 else 'fp32'} copies={copies:3d}: {us:7.2f} us")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=100)
    ap.add_argument("--rows", type=int, nargs="*", default=ROWS)
    args = ap.parse_args()
    with torch.inference_mode():
        for cs_bf16 in (False, True):
            for n in args.rows:
                bench(n, args.copies, cs_bf16)
