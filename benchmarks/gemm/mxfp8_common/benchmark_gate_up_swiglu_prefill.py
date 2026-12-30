# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``prepare_mxfp8_gate_up_swiglu_mxfp8_prefill`` (each SiLU variant) against the separate launches
it replaces: the blockscale gate_up GEMM on the same (16, 16)-preshuffled weight (bf16 out), ``silu_and_mul(limit)``
and the group-32 MXFP8 quant (the chain ``test_gate_up_swiglu_prefill.py`` compares ``exp_rcp`` with bit for bit).

N 4608 x K 5120 (DeepSeek-V4.1-Flash's shared-expert gate_up). Per row count one graph per arm cycles over weight
copies larger than the 256 MB MALL (HBM-cold weights); the entry's time includes its activation-scale shuffle. Arms
alternate A B .. B A, 5 rounds of 5 replays: median us per call (min-max over the rounds).

Run: python3 benchmarks/gemm/mxfp8_common/benchmark_gate_up_swiglu_prefill.py [--rows 2048 4096 ...]
"""

import argparse
import statistics

import torch

from amd_kernels.gemm import prepare_mxfp8_gate_up_swiglu_mxfp8_prefill
from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

N, K, LIMIT = 4608, 5120, 10.0
F8 = torch.float8_e4m3fn
MALL_BYTES = 256 * 2**20
ROUNDS, REPLAYS = 5, 5


def block_quant(seed):
    """Random E4M3 [N, K] codes with 32x32-block E8M0 scales (a block-quantized checkpoint)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(N, K, generator=g, device="cuda") * 0.05
    b = w.view(N // 32, 32, K // 32, 32)
    e = (b.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448).log2().ceil().add(127).clamp(0, 254)
    codes = (b * torch.exp2(127 - e)[:, None, :, None]).reshape(N, K).to(F8)
    return codes, e.to(torch.uint8)


def chain(q, s, wp, blk, mid):
    from aiter import silu_and_mul
    from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

    e8 = torch.float8_e8m0fnu
    gu = gemm_a8w8_blockscale(q, wp.view(F8), s.view(e8), blk.view(e8), dtype=torch.bfloat16, isBpreshuffled=True)
    silu_and_mul(mid, gu, LIMIT)
    return per_1x32_mx_quant(mid, quant_mode="fp8")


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


def main():
    from aiter.ops.shuffle import shuffle_weight

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[2048, 2049, 4096, 8192, 15744])
    ap.add_argument("--variants", default="exp_rcp,full,rcp")
    args = ap.parse_args()
    variants = args.variants.split(",")
    copies = MALL_BYTES // (N * K) + 2
    weights = []
    for c in range(copies):
        codes, blk = block_quant(c)
        weights.append((shuffle_weight(codes, layout=(16, 16)), blk))
    handles = {v: [prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant=v) for wp, blk in weights]
               for v in variants}  # fmt: skip
    assert not any(isinstance(h, str) for hs in handles.values() for h in hs), handles
    print("rows | chain us | " + " | ".join(f"{v} us" for v in variants) + " | (min-max over rounds)")
    for m in args.rows:
        q, s = quantize_mxfp8(torch.randn(m, K, device="cuda").bfloat16())
        mid = torch.empty(m, N // 2, dtype=torch.bfloat16, device="cuda")
        arms = {"chain": capture([lambda wp=wp, blk=blk: chain(q, s, wp, blk, mid) for wp, blk in weights])}
        for v in variants:
            arms[v] = capture([lambda h=h: h(q, s) for h in handles[v]])
        names = list(arms)
        t = {k: [] for k in names}
        for r in range(ROUNDS):
            for k in names if r % 2 == 0 else names[::-1]:
                t[k].append(replay_us(arms[k], copies))
        cells = [f"{statistics.median(t[k]):.1f} ({min(t[k]):.1f}-{max(t[k]):.1f})" for k in names]
        print(f"{m} | " + " | ".join(cells), flush=True)
        arms = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
