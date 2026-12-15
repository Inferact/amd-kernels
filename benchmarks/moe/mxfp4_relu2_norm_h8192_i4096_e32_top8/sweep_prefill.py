# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the fused GEMM1 + GEMM2 prefill launch per tile config, one TP8 + EP8 rank's uniform routing, median
us per call. A config is ``bm:pf1:ni:nb1:tn2:pf2:nb2:nwv:afull:ks`` (``host.PREFILL_CONFIG``)."""
import argparse
import statistics

import torch
from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, prefill
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.kernel import H, I, max_blocks

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import make_experts, make_routes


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="2048,4096,8192,16384,32768")
    p.add_argument("--configs", default=":".join(str(int(v)) for v in host.PREFILL_CONFIG))
    p.add_argument("--reps", type=int, default=50)
    a = p.parse_args()
    w = ExpertWeights.from_row_major(*make_experts())
    cfgs = [tuple(int(v) for v in c.split(":")) for c in a.configs.split(",")]
    for n in [int(t) for t in a.tokens.split(",")]:
        x = torch.randn((n, H), device="cuda").bfloat16()
        ids, wt = make_routes(n, "uniform", seed=n)
        flops = 4 * int((ids >= 0).sum()) * H * I
        for bm, pf1, ni, nb1, tn, pf2, nb2, nwv, afull, ks in cfgs:
            xq = torch.empty((n, H), dtype=torch.uint8, device="cuda")
            xs = torch.empty((n, H // 32), dtype=torch.uint8, device="cuda")
            sid, wts, eids, nv, _, _, _ = host.route_sort(ids, wt, bm, x=x, xq=xq, xs=xs)
            rows = sid.numel()
            q = torch.empty(rows * I, dtype=torch.uint8, device="cuda")
            s = torch.empty(rows * (I // 32), dtype=torch.uint8, device="cuda")
            y = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
            ssq = torch.empty((rows, H // tn), dtype=torch.float32, device="cuda")
            exe = prefill.compile_gemms_sorted(bm=bm, pf1=pf1, ni=ni, nb1=nb1, tn2=tn, pf2=pf2, nb2=nb2, nwv=nwv,
                                               afull=bool(afull), ks=ks)
            ready = host.prefill_ready_counters(x.device, bm)
            us = replay_us(lambda: _run_compiled(
                exe, xq.view(-1), xs.view(-1), w.w1.view(-1), w.w1_scale.view(-1), q, s, w.w2.view(-1),
                w.w2_scale.view(-1), y.view(torch.int32).view(-1), ssq.view(-1), sid, wts, eids, nv, ready, n, rows,
                max_blocks(n, bm), torch.cuda.current_stream()), a.reps)
            cfg = ":".join(str(v) for v in (bm, pf1, ni, nb1, tn, pf2, nb2, nwv, afull, ks))
            print(f"T {n:6d} {cfg:28s} {us:8.1f} us {flops / us / 1e6:6.0f} TFLOP/s", flush=True)


if __name__ == "__main__":
    main()
