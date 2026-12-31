# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``relu2_gemm2_mxfp8`` for one tensor-parallel rank (256 experts, ``--cols`` rows of each W2: 1024
at TP8, 2048 at TP4), uniform and skewed routing; the rank's W2 slice (0.54 / 1.07 GB) exceeds the caches, so each
replay streams it from HBM. Median us per call over ``--reps`` replays: the entry on ``[routes, 4096]`` rows, the
entry on the ``[tp, routes, 4096 / tp]`` K blocks of an uncached buffer (an all-gather's slots, as copy engines fill
them), and the stage 2 vLLM serves on the rows (route sort with its zeroed output, e8m0 sort, CK-Tile MXFP8 x MXFP4
stage 2)."""
import argparse
import ctypes
import statistics
from types import SimpleNamespace

import torch
from amd_kernels.moe import relu2_gemm2_mxfp8

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import make_routes

H, I, E = 8192, 4096, 256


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
    w = torch.randint(0, 256, (E, cols, I // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.randint(115, 121, (E * cols, I // 32), dtype=torch.uint8, device="cuda", generator=g)
    u8 = torch.uint8
    return (shuffle_weight_a16w4(w, 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(s, E, False).view(u8).contiguous())


def uncached(nbytes: int) -> torch.Tensor:
    """A device buffer allocated uncached (``hipDeviceMallocUncached``), as the all-gather's IPC buffer; never freed."""
    hip = ctypes.CDLL("libamdhip64.so")
    ptr = ctypes.c_void_p()
    assert hip.hipExtMallocWithFlags(ctypes.byref(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(3)) == 0
    cai = dict(shape=(nbytes,), typestr="|u1", data=(ptr.value, False), version=3)
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


def vllm_path(q, s, w2, w2s, ids, cols):
    """The stage 2 vLLM serves on these weights: every route its own top-1 row sorted at block 32 (zeroing the
    output), the e8m0 scales sorted to match, CK-Tile stage 2."""
    from aiter import ActivationType, dtypes
    from aiter.fused_moe import cktile_moe_stage2, moe_sorting
    from aiter.ops.quant import mxfp4_moe_sort_hip

    routes = q.shape[0]
    bm = 32
    ones = torch.ones((routes, 1), dtype=torch.float32, device=q.device)
    w1_like = torch.empty(1, dtype=torch.uint8, device=q.device).expand(E, 1, cols // 2)
    flat = ids.reshape(-1, 1)

    def run():
        sid, swt, eids, nv, out = moe_sorting(flat, ones, E, cols, torch.bfloat16, block_size=bm)
        sorted_scale = torch.empty(-(-sid.shape[0] // 32) * 32, -(-(I // 32) // 8) * 8, dtype=dtypes.fp8_e8m0,
                                   device=q.device)
        mxfp4_moe_sort_hip(sorted_scale, s.view(dtypes.fp8_e8m0), sid, nv, routes, I)
        cktile_moe_stage2(q.view(dtypes.fp8).view(routes, 1, I), w1_like, w2.view(torch.float4_e2m1fn_x2), sid, eids,
                          nv, out, 1, w2s.view(dtypes.fp8_e8m0), sorted_scale, bm, activation=ActivationType.Relu2,
                          sorted_weights=swt)
        return out

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="512,1024,2048,4096,8192,16384")
    p.add_argument("--cols", default="1024,2048")
    p.add_argument("--dist", default="uniform,skew")
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import reference as ref

    tokens = [int(t) for t in a.tokens.split(",")]
    buf = uncached(max(tokens) * 8 * (I + I // 32))
    print(f"{'cols':>5} {'dist':>8} {'T':>6} {'rows':>8} {'TFLOP/s':>8} {'blocks':>8} {'vllm':>8}")
    for cols in [int(c) for c in a.cols.split(",")]:
        w2, w2s = weights(cols)
        tp = H // cols
        width = I // tp
        for dist in a.dist.split(","):
            for n in tokens:
                routes = n * 8
                g = torch.Generator(device="cuda").manual_seed(n)
                q, s = ref.quantize_mxfp8(ref.relu2(torch.randn((routes, I), device="cuda", generator=g)))
                q = q.view(torch.uint8)
                ids, _ = make_routes(n, dist, seed=n, e=E, global_e=E)
                out = torch.empty((routes, cols), dtype=torch.bfloat16, device="cuda")
                us = replay_us(lambda: relu2_gemm2_mxfp8(q, s, w2, w2s, ids, out=out), a.reps)
                bq = buf[:tp * routes * width].view(tp, routes, width)
                bs = buf[tp * routes * width:tp * routes * (width + width // 32)].view(tp, routes, width // 32)
                bq.copy_(q.view(routes, tp, width).transpose(0, 1))
                bs.copy_(s.view(routes, tp, width // 32).transpose(0, 1))
                ub = replay_us(lambda: relu2_gemm2_mxfp8(bq, bs, w2, w2s, ids, out=out), a.reps)
                uv = replay_us(vllm_path(q, s, w2, w2s, ids, cols), a.reps)
                rate = 2 * routes * cols * I / us / 1e6
                print(f"{cols:5d} {dist:>8} {n:6d} {us:8.1f} {rate:8.0f} {ub:8.1f} {uv:8.1f}", flush=True)


if __name__ == "__main__":
    main()
