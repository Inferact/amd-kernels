# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of the FP8 prefill indexer scorer on gfx950 (rows x keys, us and TFLOP/s)."""

import argparse

import torch
from amd_kernels.indexer.fp8_prefill_score_d128_h32 import host

SHAPES = [(512, 32768), (512, 150000), (1024, 65536), (2048, 32768)]


def graph(fn, n=16):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(5):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / (5 * n))
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    gen = torch.Generator(device="cuda").manual_seed(7)
    print("rows x keys | us | TFLOP/s")
    for rows, keys in (SHAPES[:1] if args.quick else SHAPES):
        q = torch.randn((rows, 32, 128), device="cuda", generator=gen).to(torch.float8_e4m3fn)
        w = torch.randn(rows, 32, device="cuda", generator=gen) * 0.2
        k = torch.randn((keys, 128), device="cuda", generator=gen).to(torch.float8_e4m3fn)
        ks = torch.rand(keys, device="cuda", generator=gen) * 0.5 + 0.05
        ks0 = torch.zeros(rows, dtype=torch.int32, device="cuda")
        ke = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
        out = torch.empty(rows, keys, dtype=torch.float32, device="cuda")
        t = graph(lambda: host.score_rows(q, w, k, ks, ks0, ke, out))
        flops = rows * keys * 32 * 128 * 2
        print(f"{rows} x {keys} | {t:8.1f} | {flops / t / 1e6:6.0f}", flush=True)


if __name__ == "__main__":
    main()
