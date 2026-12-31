# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the all-experts routing (gate GEMM, top-8, expert sort, MXFP8 rows and sorted scales) against the
launches vLLM runs in its place on a TP rank: GateLinear's fp32 GEMM, ``biased_grouped_topk`` (vLLM's own top-k
kernel at one row under graph capture), then the experts' ``moe_sorting`` and
``fused_dynamic_mxfp8_quant_moe_sort``. ``--no-sort``: the launch without the sort against the same gate GEMM and top-k,
then vLLM's MXFP8 quantization of the rows (what an expert-parallel rank runs before its dispatch).
One graph of 106 calls over 106 gate copies (333 MB; the baseline's fp32 gates 667 MB: both beyond the 256 MB MALL,
so the gate comes from HBM every call, as in serving). The two graphs alternate in every round; median us of the
rounds.
Run: python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h6144/benchmark_router.py [--no-sort] [M ...]
"""
import os
import statistics
import sys

import torch

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")

from amd_kernels.moe.router_sigmoid_bias_top8_e256_h6144 import (make_routing, router_sigmoid_bias_top8_e256_h6144,
                                                                  shuffle_weight)

SCALE, BLOCK_M, COPIES = 2.5, 32, 106


def capture(calls):
    for f in calls:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in calls:
            f()
    g.replay()
    torch.cuda.synchronize()
    return g


def timing(graphs, calls, rounds=21, reps=3):
    ts = [[] for _ in graphs]
    for i in range(rounds):
        for k in range(len(graphs)) if i % 2 == 0 else reversed(range(len(graphs))):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(reps):
                graphs[k].replay()
            b.record()
            b.synchronize()
            ts[k].append(a.elapsed_time(b) * 1000 / (reps * calls))
    return [statistics.median(t) for t in ts]


def main(ms, sort=True):
    import aiter  # noqa: F401  (before vllm, as in serving)
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router.gate_linear import fp32_router_gemm_dispatch_impl
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    gen = torch.Generator(device="cuda").manual_seed(0)
    gate = (torch.randn(256, 6144, device="cuda", generator=gen) * 0.02).bfloat16()
    bias = torch.randn(256, device="cuda", generator=gen) * 0.05
    gates = [gate.float() for _ in range(COPIES)]
    shuffled = [shuffle_weight(gate) for _ in range(COPIES)]
    print(f"{'M':>4} {'baseline':>9} {'this':>7} {'speedup':>8}")
    for m in ms:
        xs = [torch.randn(m, 6144, device="cuda", generator=gen).bfloat16() for _ in range(8)]
        out = make_routing(m, "cuda", BLOCK_M, sort=sort)

        def stock(i):
            x = xs[i % 8]
            logits = fp32_router_gemm_dispatch_impl(x, gates[i], False)
            tw = torch.empty(m, 8, device="cuda")
            ti = torch.empty(m, 8, dtype=torch.int32, device="cuda")
            rocm_aiter_ops.biased_grouped_topk(logits, bias, tw, ti, 1, 1, True, SCALE)
            if not sort:
                mxfp8_e4m3_quantize(x)
                return
            s = moe_sorting(ti, tw, 256, 6144, torch.bfloat16, BLOCK_M, None, None, 0)
            fused_dynamic_mxfp8_quant_moe_sort(x, sorted_ids=s[0], num_valid_ids=s[3], token_num=m, topk=8,
                                               block_size=BLOCK_M, num_rows=None, sorted_weights=s[1],
                                               num_experts_upper_bound=256)

        def new(i):
            router_sigmoid_bias_top8_e256_h6144(xs[i % 8], shuffled[i], bias, SCALE, out=out, sort=sort)

        graphs = [capture([lambda i=i, f=f: f(i) for i in range(COPIES)]) for f in (stock, new)]
        base, this = timing(graphs, COPIES)
        print(f"{m:4d} {base:9.2f} {this:7.2f} {base / this:7.2f}x", flush=True)
        del graphs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    args = [v for v in sys.argv[1:] if v != "--no-sort"]
    main([int(v) for v in args] or [1, 2, 4, 8, 12, 16, 24, 32, 48, 64], sort="--no-sort" not in sys.argv)
