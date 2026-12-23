# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of the 6144 x 16384 rows against vLLM's Triton ``tl.dot_scaled`` linear.

    python3 benchmarks/gemm/mxfp8_n6144_k16384/benchmark_mxfp8_n6144_k16384.py [--ms 1,8,64,256,1024,8192] [--no-baseline]
"""

import argparse

from benchmarks.gemm.mxfp8_common.sweep_rows import Bench, _key, roofline_us

from amd_kernels.gemm.mxfp8_common import gemm as G

N, K = 6144, 16384


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="1,8,16,32,64,128,256,384,512,1024,2048,4096,8192")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    bench = Bench(N, K, not args.no_baseline)
    print(f"N {N} x K {K}, {bench.slots} weight copies")
    print("| M | row | us | Triton us | vs Triton | roofline us | of roofline |")
    print("|---|---|---|---|---|---|---|")
    for m in map(int, args.ms.split(",")):
        bench.set_m(m)
        us = bench.time(None, "linear", fast=False)
        base = None if args.no_baseline else bench.time("baseline", "linear", fast=False)
        roof = roofline_us(m, N, K)
        vs = "" if base is None else f"{(us / base - 1) * 100:+.0f}%"
        print(f"| {m} | {_key(G._select_config(m, N, K))} | {us:.2f} | {'' if base is None else f'{base:.2f}'} "
              f"| {vs} | {roof:.2f} | {roof / us * 100:.0f}% |", flush=True)


if __name__ == "__main__":
    main()
