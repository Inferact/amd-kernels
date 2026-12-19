# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of swa_draft_block_bf16kv against vLLM's Triton unified attention (the served TRITON_ATTN path, with
its gfx950 split-KV scratch: 16 segments) per request count: one graph = 5 draft layers on 5 distinct KV caches (full
32K windows, ~150K contexts, 64-token pages by default, --page for others), a 1 GiB read between replays so K / V
start cold; us per layer = replay / 5.
Run: python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py [--k 6] [--sweep] [n ...]
"""

import argparse

import torch
from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import plan_splits, swa_draft_block_bf16kv

W, PAGE, LAYERS, SCALE = 32768, 64, 5, 128**-0.5


def graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def timed(g, flush, iters=30):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        flush()
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / LAYERS)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--page", type=int, default=PAGE)
    ap.add_argument("n", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32])
    a = ap.parse_args()
    globals()["PAGE"] = a.page
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    fbuf = torch.ones(1 << 28, device=dev)
    fout = torch.empty(1024, device=dev)

    def flush():
        torch.sum(fbuf.view(1024, -1), dim=1, out=fout)

    k = a.k
    print(f"k={k} | n | KV MB/layer | Triton us (TB/s) | this us (TB/s) [splits] | speedup")
    for n in a.n:
        seqs = (150000 + torch.randint(0, 2048, (n,), generator=gen) + k).to(torch.int32)
        nblk = (int(seqs.max()) + PAGE - 1) // PAGE
        win = W // PAGE + 2
        bt = torch.zeros(n, nblk, dtype=torch.int32)
        perm = torch.randperm(n * win, generator=gen).to(torch.int32) + 1
        for r in range(n):
            last = (int(seqs[r]) - 1) // PAGE
            bt[r, last - win + 1:last + 1] = perm[r * win:(r + 1) * win]
        bt, sl = bt.to(dev), seqs.to(dev)
        caches = [torch.randn(n * win + 1, 1, PAGE, 256, generator=gen).to(torch.bfloat16).to(dev)
                  for _ in range(LAYERS)]
        q = torch.randn(n * k, 8, 128, generator=gen).to(torch.bfloat16).to(dev)
        out_t, out_n = torch.empty_like(q), torch.empty_like(q)
        one = torch.ones(1, dtype=torch.float32, device=dev).expand(n, 1)
        cu = torch.arange(n + 1, dtype=torch.int32, device=dev) * k
        seg = 16  # TRITON_ATTN's split-KV segments on gfx950 (64 only on CDNA3)
        rows = 128 * min(k, 8)  # TRITON_ATTN's scratch: min(seq_threshold_3D, max_num_seqs) x query tokens
        so = torch.empty(rows, 8, seg, 128, device=dev)
        sm = torch.empty(rows, 8, seg, device=dev)
        ss = torch.empty_like(sm)

        def triton():
            for c in caches:
                kc, vc = c.transpose(1, 2).split(128, dim=-1)
                unified_attention(q=q, k=kc, v=vc, out=out_t, cu_seqlens_q=cu, max_seqlen_q=k, seqused_k=sl,
                                  max_seqlen_k=int(seqs.max()), softmax_scale=SCALE, causal=True,
                                  window_size=(W - 1, 0), block_table=bt, softcap=0, q_descale=None, k_descale=one,
                                  v_descale=one, seq_threshold_3D=128, num_par_softmax_segments=seg,
                                  softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=ss)

        def ours(splits=None):
            def f():
                for c in caches:
                    swa_draft_block_bf16kv(q, c, bt, sl, k, SCALE, W, True, out_n, splits=splits)
            return f
        mb = n * (W + k - 1) * 512 / 1e6
        tt = timed(graph(triton), flush)
        best = (timed(graph(ours()), flush), plan_splits(n))
        if a.sweep:
            for s in (4, 8, 16, 32):
                t = timed(graph(ours(s)), flush)
                print(f"    splits {s:2d}: {t:7.1f} us")
                best = min(best, (t, s))
        print(f"k={k} | {n:3d} | {mb:7.1f} | {tt:7.1f} ({mb / tt:.2f}) | {best[0]:7.1f} ({mb / best[0]:.2f}) "
              f"[{best[1]}] | {tt / best[0]:.2f}x", flush=True)
        del caches


if __name__ == "__main__":
    with torch.inference_mode():
        main()
