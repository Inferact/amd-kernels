# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of ``mxfp8_q_rope_fp8_kv_insert`` against the served chain on gfx950.

Served chain: the bf16 MXFP8 GEMM vLLM runs for this projection on the producer's codes and row-major scales
(``gemm_a8w8_blockscale_bpreshuffle``), then ``rope_fp8_kv_insert``. Both read the same codes (the entry with the
scales in the shuffled layout) from one weight among copies larger than the LLC (cold, as in the decode step), each
call with its own inputs, positions and slots. Rounds alternate A B B A; each is the median of 7 x 8 replays of a graph
holding 2 calls per weight copy, us per call. The first call of each path is checked against the other's bytes.

  python3 benchmark_chain.py [--ms 324,612,666] [--rounds 4] [--out result.json] [--row-major-parents P,P | none | all]
"""

import argparse
import json
import statistics

import torch
from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import (
    mxfp8_q_rope_fp8_kv_insert,
    preshuffle_weight_scale,
)
from amd_kernels.attention.rope_fp8_kv_insert_h64_d512_rot64 import rope_fp8_kv_insert

N, K, H, D = 32768, 1280, 64, 512
COLD = 400 << 20
BS = 32
CS_ROWS = 262144
F8, E8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
ROWS = "64,96,100,128,160,192,256,257,264,288,324,432,512,576,612,640,666,720,768,1024"


def timeit_graph(calls, inner=2, replays=8, rounds=7, warmup=3):
    for c in calls:
        c()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(len(calls) * inner):
            calls[i % len(calls)]()
    torch.cuda.synchronize()
    for _ in range(warmup):
        graph.replay()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(rounds)]
    for start, end in events:
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1e3 / (replays * len(calls) * inner) for s, e in events)


def weights(copies):
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(1)
    w = torch.randn(N, K, generator=g, device="cuda") * 0.05
    b = w.view(N // 32, 32, K // 32, 32)
    e = (b.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448).log2().ceil().add(127).clamp(0, 254)
    codes = (b * torch.exp2(127 - e)[:, None, :, None]).reshape(N, K).to(F8)
    blocks = e.to(torch.uint8)
    wp, ws = shuffle_weight(codes, layout=(16, 16)), preshuffle_weight_scale(blocks)
    return [(wp.clone(), ws.clone(), blocks.clone()) for _ in range(copies)]


def inputs(m, seed, cs):
    from aiter.ops.shuffle import shuffle_scale_a16w4
    from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

    g = torch.Generator(device="cuda").manual_seed(seed)
    codes, scale = quantize_mxfp8(torch.randn(m, K, generator=g, device="cuda").bfloat16())
    full = torch.full(((m + 31) // 32 * 32, K // 32), 127, dtype=torch.uint8, device="cuda")
    full[:m] = scale
    pages = (m + BS - 1) // BS + 4
    return dict(codes=codes, scale=full[:m], scale_sh=shuffle_scale_a16w4(full, 1, False),
                kv=(torch.randn(m, D, generator=g, device="cuda") * 2).bfloat16(),
                pos=torch.randint(0, CS_ROWS, (m,), generator=g, device="cuda"),
                slots=torch.randperm(pages * BS, generator=g, device="cuda")[:m],
                cache=torch.zeros(pages, BS, D, dtype=F8, device="cuda"),
                q=torch.empty(m, H, D, dtype=F8, device="cuda"),
                cs=cs, one=torch.ones(1, device="cuda"))  # fmt: skip


def served(w, t):
    from aiter import gemm_a8w8_blockscale_bpreshuffle

    wp, _, blocks = w
    y = gemm_a8w8_blockscale_bpreshuffle(t["codes"], wp, t["scale"].view(E8), blocks.view(E8), dtype=torch.bfloat16)
    rope_fp8_kv_insert(y.view(-1, H, D), t["kv"], t["q"], t["cache"], t["slots"], t["pos"], t["cs"], t["one"], t["one"])


def entry(w, t):
    wp, ws, _ = w
    mxfp8_q_rope_fp8_kv_insert(t["codes"], t["scale_sh"], wp, ws, t["kv"], t["q"], t["cache"], t["slots"], t["pos"],
                               t["cs"], t["one"], t["one"])  # fmt: skip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ms", default=ROWS)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--out", default="")
    p.add_argument("--row-major-parents", default=None, help="P,P,...: the 256-row parent counts whose multi-round "
                   "launches walk the tiles row-major (host.ROW_MAJOR_PARENTS); 'none' or 'all'")
    args = p.parse_args()
    if args.row_major_parents is not None:
        from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import host

        v = args.row_major_parents
        host.ROW_MAJOR_PARENTS = (frozenset() if v == "none" else frozenset(range(1 << 20)) if v == "all"
                                  else frozenset(int(x) for x in v.split(",")))  # fmt: skip
    copies = max(2, -(-COLD // (N * K)))
    ws = weights(copies)
    g = torch.Generator(device="cuda").manual_seed(7)
    ang = torch.rand(CS_ROWS, 32, generator=g, device="cuda") * 6.283
    cs = torch.cat([ang.cos(), ang.sin()], dim=1).contiguous()
    res = []
    for m in [int(v) for v in args.ms.split(",")]:
        sets = [inputs(m, 1000 + 7 * m + i, cs) for i in range(copies)]
        served(ws[0], sets[0])
        want = (sets[0]["q"].clone(), sets[0]["cache"].clone())
        entry(ws[0], sets[0])
        assert torch.equal(sets[0]["q"].view(torch.uint8), want[0].view(torch.uint8))
        assert torch.equal(sets[0]["cache"].view(torch.uint8), want[1].view(torch.uint8))
        paths = {"entry": entry, "served": served}
        t = {k: [] for k in paths}
        for r in range(args.rounds):
            for k in (("entry", "served") if r % 2 == 0 else ("served", "entry")):
                t[k].append(timeit_graph([lambda i=i, f=paths[k]: f(ws[i], sets[i]) for i in range(copies)]))
        med = {k: statistics.median(v) for k, v in t.items()}
        print(f"M {m:4d}: entry {med['entry']:6.2f} us, served {med['served']:6.2f} us, "
              f"{med['entry'] - med['served']:+.2f} us", flush=True)
        res.append({"m": m, **med})
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
