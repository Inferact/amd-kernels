# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the sorted launches at decode token counts (``host._use_sorted_decode``) per tile config and column
tile rotation, A B B A against ``host.SORTED_DECODE_CONFIG`` as shipped (rotated, padding rows skipped) over
``--layers`` weight sets; median us per call. Every config skips the padding rows' activation bytes where the kernel
takes it (``qs``: a GEMM2 ring, bm <= 64), as the decode tier does. ``--table``: only the launches the entry takes
outside ``host.SORTED_DECODE_TOKENS`` (the fused launch, above ``host.PREFILL_ABOVE`` the prefill launches), which sets
the sorted launch's token range; ``--w2-rows``: w2 in the row layout, with ``host.SORTED_DECODE_CONFIG_W2R`` and the row
skip as A."""
import argparse
import statistics

import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host

from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.workload import (EPS, make_activation, make_experts,
                                                                       make_norm_scale, make_routes)

RANK_OFFSET = 96  # rank 3's experts of 256
TABLE = ()  # the candidate of ``--table``

# bm:pf1:ni:nb1:tn2:pf2:nb2:nwv:afull:ks (``host.PREFILL_CONFIG``): the two configs of ``host`` and neighbours the
# kernel accepts (8 waves need bm >= 64 and rings, 4 waves GEMM2 columns <= 256, bm 16 no ring and no whole-line DMA)
CANDIDATES = (
    host.PREFILL_CONFIG,
    host.SORTED_DECODE_CONFIG,
    (32, 3, 4, 3, 256, 3, 3, 4, True, 1),
    (32, 4, 4, 3, 256, 4, 3, 4, True, 1),
    (32, 3, 4, 4, 256, 3, 4, 4, True, 1),
    (32, 4, 2, 4, 256, 4, 4, 4, True, 1),
    (32, 4, 4, 4, 256, 4, 4, 4, False, 1),
    (32, 4, 4, 4, 256, 4, 4, 4, True, 2),
    (16, 4, 4, 0, 256, 4, 0, 4, False, 1),
    (16, 4, 2, 0, 256, 4, 0, 4, False, 1),
    (64, 3, 4, 3, 256, 3, 3, 4, True, 1),
    (64, 3, 4, 3, 256, 3, 3, 8, True, 1),
)


def make_inputs(dist, n, seed):
    xc, xs = make_activation(n, seed=seed)
    ids, wt = make_routes(n, dist, seed=seed)
    glob = torch.where(ids >= 0, ids + RANK_OFFSET, torch.full_like(ids, 7))
    return xc, xs, glob, wt, torch.empty((n, 8192), dtype=torch.bfloat16, device="cuda")


def call(cfg, rotate, w, ns, inputs):
    xc, xs, ids, wt, out = inputs
    if cfg == TABLE:
        sizes, host.SORTED_DECODE_TOKENS = host.SORTED_DECODE_TOKENS, {False: (0, -1), True: (0, -1)}
        try:
            return host.mxfp4_experts(xc, xs, w, wt, ids, ns, EPS, out=out, expert_offset=RANK_OFFSET)
        finally:
            host.SORTED_DECODE_TOKENS = sizes
    qs = bool(cfg[6] > 0 and cfg[0] <= 64)
    return host._experts_prefill_fused(xc, xs, w, wt, ids, ns, EPS, out, RANK_OFFSET, cfg, rotate=rotate, qs=qs,
                                       skip=w.w2_rows)


def graph_of(cfg, rotate, ws, ns, inputs):
    call(cfg, rotate, ws[0], ns, inputs[0])  # compiles and allocates the counters before capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for w, x in zip(ws, inputs):
            call(cfg, rotate, w, ns, x)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def replay_us(graph, calls, replays):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1e3 / (replays * calls)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", default="288,360,448")
    p.add_argument("--dist", default="skew")
    p.add_argument("--configs", help="comma-separated, as CANDIDATES (default: CANDIDATES)")
    p.add_argument("--rotate", default="1", help="comma-separated 0 / 1: candidate column tiles rotated by expert id")
    p.add_argument("--table", action="store_true")
    p.add_argument("--w2-rows", action="store_true")
    p.add_argument("--layers", type=int, default=8, help="distinct weight sets, one call each per graph")
    p.add_argument("--rounds", type=int, default=5, help="A B B A passes")
    p.add_argument("--replays", type=int, default=20)
    a = p.parse_args()
    cfgs = [tuple(int(v) for v in c.split(":")) for c in a.configs.split(",")] if a.configs else CANDIDATES
    if a.table:
        cfgs = (TABLE,)
    best = host.SORTED_DECODE_CONFIG_W2R if a.w2_rows else host.SORTED_DECODE_CONFIG
    ws = [ExpertWeights.from_row_major(*make_experts(seed=layer), w2_rows=a.w2_rows) for layer in range(a.layers)]
    ns = make_norm_scale()
    print(f"{'dist':>8} {'T':>4} {'config':<24} {'us':>8} {'A us':>8} {'us / A':>7}")
    for dist in a.dist.split(","):
        for n in [int(t) for t in a.tokens.split(",")]:
            inputs = [make_inputs(dist, n, 1000 * n + layer) for layer in range(a.layers)]
            shipped = graph_of(best, True, ws, ns, inputs)
            for cfg, rotate in [(c, bool(int(r))) for c in cfgs for r in a.rotate.split(",")]:
                label = ":".join(str(int(v)) for v in cfg) + f" r{int(rotate)}" if cfg else "table"
                try:
                    graph = graph_of(cfg, rotate, ws, ns, inputs)
                except Exception as e:  # noqa: BLE001 - a combination the kernel rejects is skipped
                    print(f"{dist:>8} {n:4d} {label:<24} skipped: {type(e).__name__}: {str(e)[:100]}", flush=True)
                    continue
                a_us, b_us = [], []
                for _ in range(a.rounds):
                    for g, times in ((shipped, a_us), (graph, b_us), (graph, b_us), (shipped, a_us)):
                        times.append(replay_us(g, a.layers, a.replays))
                a_med, b_med = statistics.median(a_us), statistics.median(b_us)
                print(f"{dist:>8} {n:4d} {label:<24} {b_med:8.1f} {a_med:8.1f} {b_med / a_med:7.3f}", flush=True)
                del graph


if __name__ == "__main__":
    main()
