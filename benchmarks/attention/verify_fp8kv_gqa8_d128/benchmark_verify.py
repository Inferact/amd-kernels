# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``verify_fp8kv`` against the path vLLM serves today for Ergo's global layers (paged attention over the e4m3 cache
with fp8 K / V descales), CUDA-graph replay, us per call.

KV cold: a 6 GiB e4m3 pool in vLLM's layout (128-token pages viewed as 32-token kernel blocks, 128 K then 128 V bytes
per token), random pages, and enough distinct batches per graph (each its own pages, queries and outputs) to stream
>= 1.5 GiB per replay, past the 256 MB Infinity Cache. Contexts: ``u128k`` / ``u32k`` / ``u300k`` every request,
``ragged`` uniform in 30K..300K (seeded). ``--isolated``: a 1 GiB read before every call, as when the call sits between
other kernels in a step; the read's own time is subtracted. ``--tier``: force one kernel mode, to sweep the
crossovers in ``host.py``. ``--kv-heads``: KV heads per GPU (8 query heads each)."""

import argparse
import math
import random

import torch

from amd_kernels.attention import verify_fp8kv
from amd_kernels.attention.verify_fp8kv_gqa8_d128 import host

D, HQ, BS, PAGE = 128, 8, 32, 128


def pool(gb, kv_heads=1):
    nblk = int(gb * 2**30) // (kv_heads * BS * 256) // 4 * 4
    kv = torch.empty((nblk, kv_heads, BS, 256), dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(1)
    for i in range(0, nblk, 1 << 16):
        j = min(nblk, i + (1 << 16))
        x = torch.randn((j - i, kv_heads, BS, 256), device="cuda", generator=g) * 1.5
        kv[i:j] = x.to(torch.float8_e4m3fn).view(torch.uint8)
    return kv


def contexts(n, kind):
    if kind == "ragged":
        r = random.Random(1000 + 1000 * n)
        return [r.randint(30_000, 300_000) for _ in range(n)]
    return [{"u32k": 32, "u128k": 128, "u300k": 300}[kind] * 1024] * n


def make_batch(kv, ctxs, ql, seed):
    seq = [c + ql for c in ctxs]
    g = torch.Generator().manual_seed(seed)
    maxb = (max(math.ceil(s / BS) for s in seq) + 3) // 4 * 4
    bt = torch.zeros((len(seq), maxb), dtype=torch.int32)
    per = PAGE // BS
    need = sum(math.ceil(s / PAGE) for s in seq)
    assert need <= kv.shape[0] // per, f"{need} pages needed, the pool has {kv.shape[0] // per}"
    pages = torch.randperm(kv.shape[0] // per, generator=g)[:need]
    o = 0
    for i, s in enumerate(seq):
        p = pages[o : o + math.ceil(s / PAGE)]
        o += p.numel()
        blocks = (p[:, None] * per + torch.arange(per)[None, :]).reshape(-1)
        bt[i, : blocks.numel()] = blocks.int()
    n = len(seq)
    return dict(
        q=torch.randn((n * ql, HQ * kv.shape[1], D), generator=g).bfloat16().cuda(), bt=bt.cuda(),
        seq=torch.tensor(seq, dtype=torch.int32, device="cuda"),
        qsl=torch.arange(0, n * ql + 1, ql, dtype=torch.int32, device="cuda"), max_seq=max(seq),
        out=torch.empty((n * ql, HQ * kv.shape[1], D), dtype=torch.bfloat16, device="cuda"),
    )


def graph_us(fns, iters, flush=None):
    if flush is not None:
        fns = [(lambda f=f: (flush(), f())) for f in fns]
    for f in fns:
        f()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for f in fns:
            f()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns:
            f()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / len(fns))
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="u128k,ragged,u32k,u300k")
    ap.add_argument("--qls", default="7,9")
    ap.add_argument("--reqs", default="1,2,4,8,16,32")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--page", type=int, default=PAGE, help="vLLM page size (multiple of 32), as 32-token blocks")
    ap.add_argument("--isolated", action="store_true", help="a 1 GiB read before every call (its time subtracted)")
    ap.add_argument("--tier", choices=("auto", "four", "single", "ranges"), default="auto",
                    help="force 4-wave or single-wave one-request workgroups, or the equal-range kernel")
    ap.add_argument("--kv-heads", type=int, default=1)
    a = ap.parse_args()
    if a.tier != "auto":
        host.FOUR_WAVE_MIN_CUS = host.LONG_BLOCK_FOUR_WAVE_MIN_CUS = 1 if a.tier == "four" else 1 << 20
        host.FOUR_WAVE_MIN_KV_HEADS = 1 if a.tier == "four" else 1 << 20
        host.SINGLE_WAVE_MIN_CUS = 1 if a.tier == "single" else 1 << 20
        host.SINGLE_WAVE_MAX_TILES = 1 << 20
    globals()["PAGE"] = a.page
    kv = pool(6.0 * a.kv_heads, a.kv_heads)  # the same pages per KV head at every head count
    f8 = kv.view(torch.float8_e4m3fn)
    kc, vc = f8[..., :D].transpose(1, 2), f8[..., D:].transpose(1, 2)
    ks = torch.tensor(1.0, device="cuda")
    vs = torch.tensor(1.0, device="cuda")
    scale = D**-0.5
    flush = read_us = None
    if a.isolated:
        buf, sink = torch.empty(1 << 28, device="cuda"), torch.empty(1, device="cuda")

        def flush():
            torch.sum(buf.view(1, -1), dim=1, out=sink)

        read_us = graph_us([lambda: None] * 8, a.iters, flush)
    print("case    ql reqs rows  KV MB  baseline_us  new_us  speedup  new_TB/s")
    for kind in a.kinds.split(","):
        for ql in map(int, a.qls.split(",")):
            for n in map(int, a.reqs.split(",")):
                ctxs = contexts(n, kind)
                mb = sum(c + ql for c in ctxs) * 256 * a.kv_heads / 1e6
                copies = max(2, min(64, math.ceil(1.5 * 2**30 / (mb * 1e6))))
                bs = [make_batch(kv, ctxs, ql, 17 * i + n) for i in range(copies)]
                new = graph_us(
                    [lambda b=b: verify_fp8kv(b["q"], kv, b["bt"], b["seq"], ql, scale, ks, vs, b["out"]) for b in bs],
                    a.iters, flush,
                ) - (read_us or 0.0)
                base = float("nan")
                if not a.no_baseline:
                    from aiter.ops.triton.attention.unified_attention import unified_attention

                    def ua(b):
                        unified_attention(
                            q=b["q"], k=kc, v=vc, out=b["out"], cu_seqlens_q=b["qsl"], max_seqlen_q=ql,
                            seqused_k=b["seq"], max_seqlen_k=b["max_seq"], softmax_scale=scale, causal=True,
                            alibi_slopes=None, window_size=(-1, -1), block_table=b["bt"], softcap=0.0, q_descale=None,
                            k_descale=ks.expand((n, a.kv_heads)), v_descale=vs.expand((n, a.kv_heads)), sinks=None)

                    base = graph_us([lambda b=b: ua(b) for b in bs], a.iters, flush) - (read_us or 0.0)
                print(f"{kind:7s} {ql:2d} {n:4d} {n * ql:4d} {mb:7.1f} {base:11.2f} {new:7.2f} {base / new:8.2f} "
                      f"{mb / new:8.2f}", flush=True)


if __name__ == "__main__":
    main()
