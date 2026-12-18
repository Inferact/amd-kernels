# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One GPU, CUDA-graph replay over rotated cold weight copies (> 768 MB), median us per call.

Stock: vLLM ``rocm_unquantized_gemm_impl`` (up, down) with ``relu_().square_()`` between, the ops Ergo's shared expert
and layer-0 FFN run. This entry: ``relu2_mlp`` (two launches), bf16 weights, and for the shared expert MXFP8 weights.
Run: python3 benchmarks/decoder/bf16_relu2_mlp_h8192/benchmark_mlp.py [--inter 1024] [--rows 7,14,...]
"""
import argparse
import statistics

import torch

from amd_kernels.decoder.bf16_relu2_mlp_h8192 import (Relu2MlpWorkspace, pack_mxfp8_weight, pack_weight,
                                                      quantize_mxfp8, relu2_mlp)
from amd_kernels.decoder.bf16_relu2_mlp_h8192.reference import HIDDEN


def replay_us(fns, rounds=7, reps=10):
    for f in fns:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / reps / len(fns))
    return statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inter", type=int, default=1024)
    p.add_argument("--rows", default="7,14,28,56,72,112,144,224,288")
    a = p.parse_args()
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as gemm

    inter = a.inter
    nc = max(2, (768 << 20) // (4 * inter * HIDDEN))
    g = torch.Generator(device="cuda").manual_seed(0)
    w1 = [(torch.randn(inter, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16() for _ in range(nc)]
    w2 = [(torch.randn(HIDDEN, inter, device="cuda", generator=g) * 0.02).bfloat16() for _ in range(nc)]
    w1p = [pack_weight(w) for w in w1]
    w2p = [pack_weight(w) for w in w2]
    ws = Relu2MlpWorkspace(inter, torch.device("cuda"))
    fp8 = inter == 1024
    if fp8:
        f1 = [pack_mxfp8_weight(*quantize_mxfp8(w)) for w in w1]
        f2 = [pack_mxfp8_weight(*quantize_mxfp8(w)) for w in w2]
        ws8 = Relu2MlpWorkspace(inter, torch.device("cuda"), fp8=True)
    print(f"inter {inter}, {nc} weight copies")
    print(f"{'rows':>5} {'stock':>8} {'bf16':>8} {'speedup':>8}" + (f" {'mxfp8':>8} {'speedup':>8}" if fp8 else ""))
    for rows in map(int, a.rows.split(",")):
        x = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
        outs = [torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda") for _ in range(nc)]
        t_stock = replay_us([lambda i=i: gemm(gemm(x, w1[i]).relu_().square_(), w2[i]) for i in range(nc)])
        t_new = replay_us([lambda i=i: relu2_mlp(ws, x, w1p[i], w2p[i], outs[i]) for i in range(nc)])
        line = f"{rows:5d} {t_stock:8.2f} {t_new:8.2f} {t_stock / t_new:7.2f}x"
        if fp8:
            t8 = replay_us([lambda i=i: relu2_mlp(ws8, x, f1[i], f2[i], outs[i]) for i in range(nc)])
            line += f" {t8:8.2f} {t_stock / t8:7.2f}x"
        print(line, flush=True)


if __name__ == "__main__":
    main()
