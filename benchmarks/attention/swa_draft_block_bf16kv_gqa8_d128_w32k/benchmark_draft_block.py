# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay time of swa_draft_block_bf16kv against vLLM's Triton unified attention as TRITON_ATTN launches it for
the layer (its metadata builder's split-KV threshold, segment count and scratch for the KV-head count) per request
count: one graph = 5 draft layers on 5 distinct KV caches (full 32K windows, ~150K contexts, 64-token pages by
default, --page for others), a 1 GiB read between replays so K / V start cold; us per layer = replay / 5.
Run: python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py [--kv-heads 2]
     [--k 6] [--page 32] [--sweep] [n ...]
"""

import argparse

import torch
from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import host, swa_draft_block_bf16kv

W, PAGE, LAYERS, SCALE = 32768, 64, 5, 128**-0.5
MAX_NUM_SEQS = 256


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


def triton_scratch(k, hkv, dev):
    """(threshold, segments, output, max, expsum) of TritonAttentionMetadataBuilder for 8 ``hkv`` / ``hkv`` heads."""
    from vllm.platforms.rocm import get_cdna_version
    from vllm.v1.attention.backends.triton_attn import MIN_LAUNCH_GRID_SIZE_2D, NUM_PAR_SOFTMAX_SEGMENTS
    from vllm.v1.attention.ops.triton_unified_attention import MAX_3D_QUERY_LEN

    threshold = MIN_LAUNCH_GRID_SIZE_2D // hkv
    seg = NUM_PAR_SOFTMAX_SEGMENTS
    rows = min(threshold, MAX_NUM_SEQS) * min(1 + k, MAX_3D_QUERY_LEN)
    if get_cdna_version() == 3:
        max64 = (2 * torch.cuda.get_device_properties(dev).multi_processor_count - 1) // (seg * hkv)
        rows = max(min(max64, min(threshold, MAX_NUM_SEQS)) * min(1 + k, MAX_3D_QUERY_LEN), -(-rows // 4))
        seg = 64
    return (threshold, seg, torch.empty(rows, 8 * hkv, seg, 128, device=dev),
            torch.empty(rows, 8 * hkv, seg, device=dev), torch.empty(rows, 8 * hkv, seg, device=dev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=1, choices=(1, 2))
    ap.add_argument("--sweep", action="store_true", help="time the few-request path and the split counts too")
    ap.add_argument("--page", type=int, default=PAGE)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("n", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32])
    a = ap.parse_args()
    globals()["PAGE"] = a.page
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    dgen = torch.Generator(dev).manual_seed(0)
    fbuf = torch.ones(1 << 28, device=dev)
    fout = torch.empty(1024, device=dev)

    def flush():
        torch.sum(fbuf.view(1024, -1), dim=1, out=fout)

    k, hkv = a.k, a.kv_heads
    threshold, seg, so, sm, ss = triton_scratch(k, hkv, dev)
    merge_max, plan = ((host.MERGE_MAX_REQS, host.plan_splits) if hkv == 1
                       else (host.MERGE_MAX_REQS_KV2, host.plan_splits_kv2))
    print(f"Triton: split-KV up to {threshold} query blocks, {seg} segments, scratch rows {so.shape[0]}")
    print(f"k={k} page={PAGE} | n | KV MB/layer | Triton us (TB/s) [kernel] | this us (TB/s) [path] | speedup")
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
        caches = [torch.randn(n * win + 1, hkv, PAGE, 256, generator=dgen, device=dev).to(torch.bfloat16)
                  for _ in range(LAYERS)]
        q = torch.randn(n * k, 8 * hkv, 128, generator=dgen, device=dev).to(torch.bfloat16)
        out_t, out_n = torch.empty_like(q), torch.empty_like(q)
        one = torch.ones(1, dtype=torch.float32, device=dev).expand(n, hkv)
        cu = torch.arange(n + 1, dtype=torch.int32, device=dev) * k
        split_kv = n * -(-k // 2) <= threshold and so.shape[0] >= n * k

        def triton():
            for c in caches:
                kc, vc = c.transpose(1, 2).split(128, dim=-1)
                unified_attention(q=q, k=kc, v=vc, out=out_t, cu_seqlens_q=cu, max_seqlen_q=k, seqused_k=sl,
                                  max_seqlen_k=int(seqs.max()), softmax_scale=SCALE, causal=True,
                                  window_size=(W - 1, 0), block_table=bt, softcap=0, q_descale=None, k_descale=one,
                                  v_descale=one, seq_threshold_3D=threshold, num_par_softmax_segments=seg,
                                  softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=ss)

        def ours(**path):
            def f():
                for c in caches:
                    swa_draft_block_bf16kv(q, c, bt, sl, k, SCALE, W, True, out_n, **path)
            return f
        mb = n * hkv * (W + k - 1) * 512 / 1e6
        tt = timed(graph(triton), flush, a.iters)
        best = (timed(graph(ours()), flush, a.iters), "merge" if n <= merge_max else f"splits {plan(n)}")
        cos = float(torch.nn.functional.cosine_similarity(out_t.double().flatten(), out_n.double().flatten(), dim=0))
        assert cos > 0.99999, cos
        if a.sweep:
            paths = [("merge", {"merge": True})] if hkv * n <= host._merge.MAX_REQS else []
            paths += [(f"splits {s}", {"splits": s}) for s in host.SPLITS_KV2 if 128 <= hkv * n * s <= 2048]
            for name, path in paths:
                t = timed(graph(ours(**path)), flush, a.iters)
                print(f"    {name:9s}: {t:7.1f} us")
                best = min(best, (t, name))
        print(f"k={k} | {n:3d} | {mb:7.1f} | {tt:7.1f} ({mb / tt:.2f}) [{'split-KV' if split_kv else '2D'}] | "
              f"{best[0]:7.1f} ({mb / best[0]:.2f}) [{best[1]}] | {tt / best[0]:.2f}x", flush=True)
        del caches


if __name__ == "__main__":
    with torch.inference_mode():
        main()
