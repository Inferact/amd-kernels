# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of bf16_gemm_n32768_k8192 (shuf layout) against vLLM's lm_head GEMM (``rocm_unquantized_gemm_impl``
on the row-major shard, VLLM_ROCM_USE_AITER=1): one graph of 20 calls on 20 distinct activation sets alternating over
2 weight copies (1.07 GB > the 256 MB MALL: HBM on every call, as in serving), 10 replays x 7 alternated rounds,
median us. ``--fp32``: fp32 output against vLLM's fp32 lm_head projection (``torch.mm(x, W.t(),
out_dtype=torch.float32)``). Run: python3 benchmarks/gemm/bf16_n32768_k8192/benchmark_gemm.py [--fp32] [M ...]
"""
import os
import statistics
import sys

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

import torch

from amd_kernels import warm_up
from amd_kernels.gemm.bf16_n32768_k8192 import bf16_gemm_n32768_k8192, shuffle_weight, warmup_bf16_gemm_n32768_k8192
from amd_kernels.gemm.bf16_n32768_k8192.reference import K, N

CALLS = 20
READ_CEILING = 6.94e12  # measured on MI355X: a pure streaming read of the 537 MB the GEMM reads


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


def replay_us(graph):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / (10 * CALLS)


if __name__ == "__main__":
    f32 = "--fp32" in sys.argv
    out_dtype = torch.float32 if f32 else torch.bfloat16
    ms = [int(v) for v in sys.argv[1:] if v != "--fp32"] or [7, 14, 28, 56, 72, 96, 112, 144, 160, 192, 224, 256, 288]
    warm_up.set_auto(False)
    dev = torch.device("cuda")
    torch.manual_seed(441)
    ws = [(torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16) for _ in range(2)]
    wss = [shuffle_weight(w) for w in ws]
    warmup_bf16_gemm_n32768_k8192(dev, True, out_dtype)
    if f32:
        def base(x, w):
            return torch.mm(x, w.t(), out_dtype=torch.float32)
    else:
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as base
    floor = N * K * 2 / READ_CEILING * 1e6
    print(f"M | vLLM us | this us | speedup | read floor {floor:.1f} us: this / floor | TB/s", flush=True)
    for m in ms:
        xs = [torch.randn(m, K, device=dev).to(torch.bfloat16) for _ in range(CALLS)]
        out = torch.empty(m, N, dtype=out_dtype, device=dev)
        graphs = {"vllm": capture([lambda x=x, w=ws[i % 2]: base(x, w) for i, x in enumerate(xs)]),
                  "this": capture([lambda x=x, w=wss[i % 2]: bf16_gemm_n32768_k8192(x, w, out, shuffled=True)
                                   for i, x in enumerate(xs)])}
        times = {k: [] for k in graphs}
        for _ in range(7):
            for k, g in graphs.items():
                times[k].append(replay_us(g))
        med = {k: statistics.median(v) for k, v in times.items()}
        print(f"{m} | {med['vllm']:.1f} | {med['this']:.1f} | {med['vllm'] / med['this']:.2f} | "
              f"{med['this'] / floor:.2f} | {N * K * 2 / med['this'] / 1e6:.2f}", flush=True)
        del graphs, xs
        torch.cuda.empty_cache()
