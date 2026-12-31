# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the MXFP8 lm_head (N 129280 x K 5120) against vLLM's bf16 head (rocm_unquantized_gemm_impl on the
bf16 weight), A B B A: per M one graph of 16 calls on 16 distinct activation sets per path, one weight copy (0.66 /
1.32 GB > the 256 MB MALL: HBM on every call), 5 replays per round, median of 5 rounds. ``codes``: ``mxfp8_gemm`` on
row-major codes made before timing (a fused norm + quant producer); ``bf16``: ``mxfp8_linear`` (the quantizer launch
plus the GEMM).
Run: python3 benchmarks/gemm/mxfp8_n129280_k5120/benchmark_gemm.py [M ...]
"""
import statistics
import sys

import torch

from amd_kernels.gemm.mxfp8_common import gemm as G
from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

N, K = 129280, 5120
ROUNDS, REPLAYS, SETS = 5, 5, 16


def capture(calls):
    for f in calls[:2]:
        f()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for f in calls:
            f()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def replay_us(graph, n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(REPLAYS):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / (REPLAYS * n)


def abba(graphs, n):
    t = [[] for _ in graphs]
    for _ in range(ROUNDS):
        for i in list(range(len(graphs))) + list(reversed(range(len(graphs)))):
            t[i].append(replay_us(graphs[i], n))
    return [statistics.median(x) for x in t]


if __name__ == "__main__":
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    ms = [int(v) for v in sys.argv[1:]] or [1, 8, 16, 32, 64, 96, 128, 192, 256, 320, 384, 448, 512, 640, 768, 1024]
    dev = torch.device("cuda")
    torch.manual_seed(441)
    w = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
    wq, ws = G.preshuffle_mxfp8_weight(*quantize_mxfp8(w))
    G.warmup_mxfp8_gemm_weight(wq, ws, max(ms), torch.bfloat16)
    print("M: codes us (PF) | bf16 entry us | vLLM bf16 us | codes speedup")
    for m in ms:
        xs = [torch.randn(m, K, device=dev).to(torch.bfloat16) for _ in range(SETS)]
        qs = [G.mxfp8_e4m3_quantize_aiter(x) for x in xs]
        gc = capture([lambda q=q: G.mxfp8_gemm(q[0], q[1], wq, ws, torch.bfloat16) for q in qs])
        gl = capture([lambda x=x: G.mxfp8_linear(x, wq, ws, torch.bfloat16) for x in xs])
        gb = capture([lambda x=x: rocm_unquantized_gemm_impl(x, w) for x in xs])
        c, lin, b = abba([gc, gl, gb], SETS)
        print(f"M {m:4d}: {c:7.1f} us ({2 * m * N * K / c / 1e9:.2f}) | {lin:7.1f} us | {b:7.1f} us | {b / c:.3f}x",
              flush=True)
