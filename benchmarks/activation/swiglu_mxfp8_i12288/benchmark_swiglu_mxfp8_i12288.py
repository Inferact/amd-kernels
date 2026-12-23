# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of ``swiglu_mxfp8`` (I = 12288) against the PyTorch SwiGLU chain + MXFP8 quantizer."""
import argparse
import statistics

import torch

from amd_kernels.activation.swiglu_mxfp8_i12288 import swiglu_mxfp8
from amd_kernels.activation.swiglu_mxfp8_i12288.reference import swiglu_standard
from amd_kernels.gemm.mxfp8_common import gemm as G

I = 12288
ROWS = [7, 8, 16, 64, 128, 256, 512, 1024, 1792]
CALLS = 50


def _time(graph, rounds=5, replays=10):
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(rounds):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(replays):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / (replays * CALLS) * 1e3)
    return statistics.median(out)


def _graphs(fns, xs):
    graphs = {}
    for name, fn in fns.items():
        fn(xs[0])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for x in xs:
                fn(x)
        graphs[name] = g
    t = {k: [] for k in graphs}
    for _ in range(2):
        for k, g in graphs.items():
            t[k].append(_time(g))
    return {k: min(v) for k, v in t.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=ROWS)
    args = ap.parse_args()
    for m in args.rows:
        tile = G.prequant_code_tile_rows(m, I, I)
        xs = [(torch.randn((m, 2 * I), device="cuda") * 3).bfloat16() for _ in range(CALLS)]

        def base(x):
            act = swiglu_standard(x)
            return G.mxfp8_e4m3_quantize_shuffled(act, tile) if tile else G.mxfp8_e4m3_quantize_aiter(act)

        t = _graphs({"baseline": base, "ours": lambda x: swiglu_mxfp8(x, tile)}, xs)
        print(f"rows={m:5d} tile={tile:3d}: baseline {t['baseline']:6.2f} us | ours {t['ours']:6.2f} us | "
              f"{t['baseline'] / t['ours']:.1f}x", flush=True)


if __name__ == "__main__":
    main()
