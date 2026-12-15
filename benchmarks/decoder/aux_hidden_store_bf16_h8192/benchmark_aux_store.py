# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of ``aux_hidden_store`` per row count against the served aux path of a DBO prefill step: per
aux layer and micro-batch ``residual.to(bf16)`` (``to_bf16``), then per step the micro-batch concatenation of the five
aux states and the final hidden state (``cat2``, six) and the draft's five-way ``torch.cat(dim=-1)`` (``cat5``).
Distinct inputs per replay (more than the LLC), median of 10 rounds, us per call; the sweep of the (rows per
workgroup, cache modifier) configs is printed too.
Run: python3 benchmarks/decoder/aux_hidden_store_bf16_h8192/benchmark_aux_store.py
"""
import statistics
import sys

import torch
from amd_kernels.decoder.aux_hidden_store_bf16_h8192 import aux_hidden_store, warmup_aux_hidden_store

H = 8192
ROWS = (7, 72, 288, 1024, 2048, 8192, 16384)


def replay_us(fn, n):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(10):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(5):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / (5 * n))
    return statistics.median(ts)


def main():
    warmup_aux_hidden_store()
    rows = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else ROWS
    print("rows | to_bf16 us | strided torch copy_ us | aux_hidden_store us (TB/s) | sweep (rpw, cm): us")
    for m in rows:
        n = max(2, min(64, int(1.5e9 // (m * H * 6))))
        src = [torch.randn(m, H, device="cuda") for _ in range(n)]
        stag = [torch.empty(m, 5 * H, dtype=torch.bfloat16, device="cuda") for _ in range(n)]
        plain = [torch.empty(m, H, dtype=torch.bfloat16, device="cuda") for _ in range(n)]
        t_conv = replay_us(lambda: [plain[i].copy_(src[i]) for i in range(n)], n)
        t_strided = replay_us(lambda: [stag[i][:, 2 * H:3 * H].copy_(src[i]) for i in range(n)], n)
        t_new = replay_us(lambda: [aux_hidden_store(src[i], stag[i][:, 2 * H:3 * H]) for i in range(n)], n)
        sweep = {}
        for cfg in ((1, 0), (2, 0), (4, 0), (1, 2), (2, 2)):
            sweep[cfg] = replay_us(lambda: [aux_hidden_store(src[i], stag[i][:, 2 * H:3 * H], config=cfg)
                                            for i in range(n)], n)
        print(f"{m} | {t_conv:.2f} | {t_strided:.2f} | {t_new:.2f} ({m * H * 6 / t_new / 1e6:.2f}) | "
              + " ".join(f"{k}: {v:.2f}" for k, v in sweep.items()), flush=True)
    print("served step aux path vs direct store, DBO step of T tokens (two micro-batches of T/2):")
    for t in (4096, 16384, 32768):
        u = t // 2
        res = torch.randn(u, H, device="cuda")
        a = [torch.empty(u, H, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
        full = [torch.empty(t, H, dtype=torch.bfloat16, device="cuda") for _ in range(5)]
        stag = torch.empty(t, 5 * H, dtype=torch.bfloat16, device="cuda")
        t_conv = replay_us(lambda: a[0].copy_(res), 1)
        t_cat2 = replay_us(lambda: torch.cat(a, 0), 1)
        t_cat5 = replay_us(lambda: torch.cat(full, -1), 1)
        t_new = replay_us(lambda: aux_hidden_store(res, stag[u:, 3 * H:4 * H]), 1)
        served = 10 * t_conv + 6 * t_cat2 + t_cat5
        print(f"T={t}: served 10 x {t_conv:.1f} + 6 x {t_cat2:.1f} + {t_cat5:.1f} = {served:.0f} us | direct 10 x "
              f"{t_new:.1f} = {10 * t_new:.0f} us | saved {served - 10 * t_new:.0f} us", flush=True)


if __name__ == "__main__":
    main()
