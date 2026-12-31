# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``relu2_gemm1_mxfp8`` for one tensor-parallel rank (256 experts, ``--cols`` columns of each W1:
512 at TP8, 1024 at TP4), uniform and skewed routing; the rank's W1 slice (0.54 / 1.07 GB) exceeds the caches, so each
replay streams it from HBM. Median us per call over ``--reps`` replays: the entry on MXFP8 rows, the entry with the
bf16 -> MXFP8 row quant in front (what a bf16 caller runs), and the stage 1 vLLM serves (route sort, a
bf16-activation MXFP4 ReLU² stage 1, MXFP8 quant of its output)."""
import argparse
import statistics

import torch
from amd_kernels.moe import relu2_gemm1_mxfp8

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import make_routes

H, E = 8192, 256


def replay_us(fn, reps):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / reps)
    return statistics.median(times)


def weights(cols: int):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    g = torch.Generator(device="cuda").manual_seed(cols)
    w = torch.randint(0, 256, (E, cols, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.randint(115, 121, (E * cols, H // 32), dtype=torch.uint8, device="cuda", generator=g)
    u8 = torch.uint8
    return (shuffle_weight_a16w4(w, 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(s, E, False).view(u8).contiguous())


def vllm_path(x, w1, w1s, ids, cols):
    """The stage 1 vLLM serves on these weights: route sort at its block size, a bf16-activation MXFP4 ReLU² stage 1,
    MXFP8 quant of the output rows."""
    from aiter import ActivationType, dtypes
    from aiter.fused_moe import cktile_moe_stage1, moe_sorting
    from aiter.ops.quant import per_1x32_mx_quant_hip

    n = x.shape[0]
    bm = 16 if n * 8 < 2048 else 32 if n * 8 < 8192 else 64
    w2_like = torch.empty(1, dtype=torch.uint8, device=x.device).expand(E, H, cols // 2)
    ones = torch.ones((n, 8), dtype=torch.float32, device=x.device)
    act = torch.empty((n, 8, cols), dtype=torch.bfloat16, device=x.device)

    def run():
        sid, _, eids, nv, _ = moe_sorting(ids, ones, E, H, torch.bfloat16, block_size=bm, expert_mask=None,
                                          accumulate=False)
        cktile_moe_stage1(x, w1.view(torch.float4_e2m1fn_x2), w2_like, sid, eids, nv, act, 8, bm, None,
                          w1s.view(torch.float8_e8m0fnu), activation=ActivationType.Relu2, dtype=torch.bfloat16)
        return per_1x32_mx_quant_hip(act.view(n * 8, cols), quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0,
                                     shuffle=False)

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="64,256,1024,2048,4096,8192,16384")
    p.add_argument("--cols", default="512,1024")
    p.add_argument("--dist", default="uniform,skew")
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    print(f"{'cols':>5} {'dist':>8} {'T':>6} {'entry':>8} {'TFLOP/s':>8} {'+quant':>8} {'vllm':>8}")
    for cols in [int(c) for c in a.cols.split(",")]:
        w1, w1s = weights(cols)
        for dist in a.dist.split(","):
            for n in [int(t) for t in a.tokens.split(",")]:
                g = torch.Generator(device="cuda").manual_seed(n)
                x = (torch.randn((n, H), device="cuda", generator=g) * 0.5).bfloat16()
                xc, xs = per_1x32_mx_quant_hip(x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False)
                ids, _ = make_routes(n, dist, seed=n, e=E, global_e=E)
                q = torch.empty((n * 8, cols), dtype=torch.uint8, device="cuda")
                s = torch.empty((n * 8, cols // 32), dtype=torch.uint8, device="cuda")
                us = replay_us(lambda: relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids, out_codes=q, out_scales=s), a.reps)

                def quant_and_entry():
                    c, sc = per_1x32_mx_quant_hip(x, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0, shuffle=False)
                    relu2_gemm1_mxfp8(c, sc, w1, w1s, ids, out_codes=q, out_scales=s)

                uq = replay_us(quant_and_entry, a.reps)
                uv = replay_us(vllm_path(x, w1, w1s, ids, cols), a.reps)
                rate = 2 * n * 8 * cols * H / us / 1e6
                print(f"{cols:5d} {dist:>8} {n:6d} {us:8.1f} {rate:8.0f} {uq:8.1f} {uv:8.1f}", flush=True)


if __name__ == "__main__":
    main()
