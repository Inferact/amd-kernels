# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of ``indexer_k_norm_rope_insert`` on gfx950.

One graph holds up to 100 launches, each with its own keys, positions and slots; the median of 5 x 10 replays, us per
launch.
"""

import argparse
import statistics

import torch
from amd_kernels.indexer.indexer_k_norm_rope_fp8_insert_d128_rot64_p64 import indexer_k_norm_rope_insert

TOKENS = [64, 192, 768]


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
    pages = max(8, -(-n // 64) + 4)
    flat = torch.zeros((pages, 8448), dtype=torch.uint8, device="cuda")
    cache = flat.as_strided((pages, 64, 132), (8448, 132, 1))
    slots = torch.stack([
        torch.randperm(pages * 64, generator=torch.Generator().manual_seed(100 + i))[:n]
        for i in range(copies)
    ]).to(torch.int64).cuda()
    inputs = [
        (
            torch.randn((n, 128), generator=gen, device="cuda").bfloat16(),
            torch.randint(0, 65536, (n,), dtype=torch.int64, generator=gen, device="cuda"),
            slots[i],
        )
        for i in range(copies)
    ]
    nw = torch.randn(128, device="cuda")
    nb = torch.randn(128, device="cuda")

    def make(i):
        k, pos, slot = inputs[i]
        return lambda: indexer_k_norm_rope_insert(k, pos, cs, nw, nb, 1e-6, slot, cache, 0)

    us = timeit_graph([make(i) for i in range(copies)]) * 1e3
    print(f"tokens={n:4d} cs={'bf16' if cs_bf16 else 'fp32'} copies={copies:3d}: {us:7.2f} us")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=100)
    ap.add_argument("--tokens", type=int, nargs="*", default=TOKENS)
    args = ap.parse_args()
    with torch.inference_mode():
        for cs_bf16 in (False, True):
            for n in args.tokens:
                bench(n, args.copies, cs_bf16)
