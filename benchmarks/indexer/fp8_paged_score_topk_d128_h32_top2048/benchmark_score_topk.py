# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of the fused FP8 paged index scorer + top-2048 on gfx950.

24 distinct inputs in one graph over a 1 GiB index-page pool past the last-level cache; minimum of 15 rounds x 5
replays, us per call.
"""

import argparse

import torch
from amd_kernels.indexer.fp8_paged_score_topk_d128_h32_top2048 import host
from amd_kernels.indexer.fp8_paged_score_topk_d128_h32_top2048.reference import TOPK

NIN = 24
SHAPES = [
    (2, 6, 15360),
    (2, 6, 20480),
    (2, 6, 94208),
    (3, 4, 8192),
    (3, 4, 32768),
    (3, 4, 94208),
    (8, 5, 16384),
    (13, 5, 32768),
    (13, 5, 65536),
    (20, 4, 32768),
    (48, 4, 8192),
    (48, 4, 16384),
    (8, 4, 94208),
]


def make_set(seqs, qlen, width, pool, gen):
    rows = seqs * qlen
    blocks = width // 64
    table = torch.randint(0, pool.shape[0], (seqs, blocks), dtype=torch.int32, device="cuda", generator=gen)
    q = torch.randn((rows, 32, 128), device="cuda", generator=gen).to(torch.float8_e4m3fn)
    w = torch.randn(rows, 32, device="cuda", generator=gen) * 0.2
    lens = torch.randint(width * 3 // 4, width + 1, (seqs,), dtype=torch.int32, device="cuda", generator=gen)
    r = torch.arange(qlen, device="cuda")
    ends = (lens[:, None] - (qlen - 1 - r)[None, :]).reshape(-1).int()
    return dict(
        q_payload=q, weights=w, cache=pool, block_table=table,
        query_start_loc=torch.arange(seqs + 1, dtype=torch.int32, device="cuda") * qlen, row_ends=ends,
        max_query_len=qlen,
    )


def timed(g, n):
    ts = []
    for _ in range(15):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(5):
            g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / (5 * n))
    return min(ts)


def graph(fn):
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
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="three shapes")
    args = ap.parse_args()
    shapes = [SHAPES[2], SHAPES[0], SHAPES[-1]] if args.quick else SHAPES
    gen = torch.Generator(device="cuda").manual_seed(0)
    pool_pages = (1 << 30) // 8448
    flat = torch.randint(0, 256, (pool_pages, 8448), dtype=torch.uint8, device="cuda", generator=gen)
    flat[:, 8192:8448] = (
        (torch.rand((pool_pages, 64), device="cuda", generator=gen) * 0.5 + 0.05)
        .view(torch.uint8).reshape(pool_pages, 256)
    )
    pool = flat.as_strided((pool_pages, 64, 132), (8448, 132, 1))
    print("seqs x rows | width | fused us")
    for seqs, qlen, width in shapes:
        sets = [make_set(seqs, qlen, width, pool, gen) for _ in range(NIN)]
        rows = seqs * qlen
        idx = torch.empty(rows, TOPK, dtype=torch.int32, device="cuda")
        val = torch.empty(rows, TOPK, dtype=torch.float32, device="cuda")
        calls = [lambda s=s: host._score_topk(**s, out_indices=idx, out_scores=val, uniform=True) for s in sets]
        t = timed(graph(lambda: [c() for c in calls]), NIN)
        print(f"{seqs:3d} x {qlen} | {width:6d} | {t:7.1f}", flush=True)


if __name__ == "__main__":
    main()
