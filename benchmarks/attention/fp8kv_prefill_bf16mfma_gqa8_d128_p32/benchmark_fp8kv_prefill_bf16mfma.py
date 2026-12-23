# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay benchmark of the paged FP8-KV prefill attention with bf16 queries (one global layer, 8 query heads /
1 KV head).

Per (new tokens, prefix): ``fp8kv_prefill`` on bf16 queries (``--new-kv --k-norm``: called as by a model with normed
keys); with ``--baseline`` also the served path, rebuilt from vLLM's ROCM_AITER_FA ``extend_forward`` (CK causal over
the bf16 new tokens + per-32K-chunk gather/dequantize + asm fmha + merge), and the e4m3-query route (the caller's
static per-tensor query quantization + the FP8-MFMA kernel).
Every path is timed over the same number of replays; inputs rotate over enough cache copies to exceed the 256 MB
MALL, so every call reads its pages cold.

    python3 benchmarks/attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32/benchmark_fp8kv_prefill_bf16mfma.py --baseline
"""

import argparse
import math

import torch

from amd_kernels.attention import fp8kv_prefill
from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import plan_splits

H, D, PAGE = 8, 128, 32
SCALE = D**-0.5
FP8 = torch.float8_e4m3fn
SHAPES = "2048:0,2048:32768,2048:143360,2048:307200,4096:143360,8192:143360,16384:0,16384:32768,16384:143360,16384:307200"


def _inputs(lq, prefix, copies, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    L = lq + prefix
    np_ = -(-L // PAGE)
    total = np_ * copies + 8
    kv = torch.randn(total, 1, PAGE, 2 * D, device="cuda", generator=g).to(FP8)
    bt = torch.randperm(total, device="cuda", generator=g)[: np_ * copies].int().view(copies, 1, np_).contiguous()
    q = torch.randn(copies, lq, H, D, device="cuda", generator=g).to(torch.bfloat16)
    return kv, bt, q


def _graph_us(fn, iters):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return sorted(ts)[len(ts) // 2]


def _bf16(kv, bt, q, lq, L, kw):
    one = torch.ones(1, device="cuda")
    cu = torch.tensor([0, lq], dtype=torch.int32, device="cuda")
    sl = torch.tensor([L], dtype=torch.int32, device="cuda")
    out = torch.empty(lq, H, D, dtype=torch.bfloat16, device="cuda")
    return lambda: fp8kv_prefill(q, kv, bt, cu, sl, lq, L, out, None, one, one, SCALE, **kw)


def _e4m3(kv, bt, q, lq, L):
    from vllm import _custom_ops as ops

    one = torch.ones(1, device="cuda")
    cu = torch.tensor([0, lq], dtype=torch.int32, device="cuda")
    sl = torch.tensor([L], dtype=torch.int32, device="cuda")
    out = torch.empty(lq, H, D, dtype=torch.bfloat16, device="cuda")

    def run():
        qf = ops.scaled_fp8_quant(q.reshape(lq, -1), scale=one)[0].view(lq, H, D)
        fp8kv_prefill(qf, kv, bt, cu, sl, lq, L, out, one, one, one, SCALE)

    return run


def _vllm(kv, bt, q, lq, P):
    from aiter import flash_attn_varlen_func
    from vllm.v1.attention.backends.rocm_aiter_fa import cp_mha_gather_cache
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    chunk = 32768
    one = torch.ones(1, device="cuda")
    kc = kv.transpose(1, 2)[..., :D]
    vc = kv.transpose(1, 2)[..., D:]
    L = lq + P
    np_ = -(-L // PAGE)
    rows = kv[bt[0, :np_].long(), 0].reshape(np_ * PAGE, 2 * D)[P:L].float().to(torch.bfloat16)
    kn, vn = rows[:, :D].reshape(lq, 1, D).contiguous(), rows[:, D:].reshape(lq, 1, D).contiguous()
    cu_q = torch.tensor([0, lq], device="cuda", dtype=torch.int32)
    kf = torch.empty(chunk, 1, D, device="cuda", dtype=torch.bfloat16)
    vf = torch.empty_like(kf)
    t2b = torch.zeros(chunk, device="cuda", dtype=torch.int32)
    cuks = [torch.tensor([0, min(chunk, P - s)], device="cuda", dtype=torch.int32) for s in range(0, P, chunk)]
    starts = [torch.tensor([s], device="cuda", dtype=torch.int32) for s in range(0, P, chunk)]
    out = torch.empty(lq, H, D, dtype=torch.bfloat16, device="cuda")

    def run():
        o, lse = flash_attn_varlen_func(q=q, k=kn, v=vn, cu_seqlens_q=cu_q, cu_seqlens_k=cu_q, max_seqlen_q=lq,
                                        max_seqlen_k=lq, min_seqlen_q=0, dropout_p=0.0, softmax_scale=SCALE,
                                        causal=True, window_size=(-1, -1), return_lse=True)
        if P == 0:
            out.copy_(o)
            return
        co = cl = None
        for ci, s in enumerate(range(0, P, chunk)):
            n = min(chunk, P - s)
            cp_mha_gather_cache(key_cache=kc, value_cache=vc, key=kf[:n], value=vf[:n], block_tables=bt,
                                k_scales=one, v_scales=one, cu_seqlens_kv=cuks[ci], token_to_batch=t2b[:n],
                                seq_starts=starts[ci], dequant=True, kv_cache_layout="NHD", total_tokens=n)
            so, sl_ = flash_attn_varlen_func(q=q, k=kf[:n], v=vf[:n], cu_seqlens_q=cu_q, cu_seqlens_k=cuks[ci],
                                             max_seqlen_q=lq, max_seqlen_k=n, min_seqlen_q=0, dropout_p=0.0,
                                             softmax_scale=SCALE, causal=False, window_size=(-1, -1), return_lse=True)
            if co is None:
                co, cl = so, sl_
            else:
                to, tl = torch.empty_like(o), torch.empty_like(lse)
                merge_attn_states(output=to, output_lse=tl, prefix_output=co, prefix_lse=cl, suffix_output=so,
                                  suffix_lse=sl_)
                co, cl = to, tl
        merge_attn_states(output=out, prefix_output=co, prefix_lse=cl, suffix_output=o, suffix_lse=lse)

    run.out = out
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=SHAPES)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--new-kv", action="store_true", help="pass the new tokens' own bf16 K and V, as a model does")
    ap.add_argument("--k-norm", action="store_true", help="pass the limit on the keys' norm")
    args = ap.parse_args()
    print(f"{'new':>6} {'prefix':>7} {'splits':>6} {'bf16 q':>9} {'PF/s':>5}"
          + (f" {'served':>9} {'e4m3 q':>9} {'speedup':>7}" if args.baseline else ""))
    for sh in args.shapes.split(","):
        lq, P = map(int, sh.split(":"))
        L = lq + P
        copies = max(1, min(64, math.ceil(320e6 / (L * 256))))
        kv, bt, q = _inputs(lq, P, copies)
        kw = {}
        if args.new_kv:
            kn, vn = torch.randn(2, lq, 1, D, device="cuda").to(torch.bfloat16)
            kw.update(k_new=kn, v_new=vn)
        if args.k_norm:
            rows = [*kv.split(1024), *([kn] if args.new_kv else [])]
            kw["k_norm"] = 1.001 * max(k[..., :D].float().norm(dim=-1).max().item() for k in rows)
        fl = 4 * (lq * P + lq * (lq + 1) / 2) * D * H

        def rot(make):
            runs = [make(c) for c in range(copies)]
            return lambda: [r() for r in runs]

        t = _graph_us(rot(lambda c: _bf16(kv, bt[c], q[c], lq, L, kw)), args.iters) / copies
        line = f"{lq:6d} {P:7d} {plan_splits(1, lq, L):6d} {t:9.1f} {fl / t / 1e9:5.2f}"
        if args.baseline:
            tv = _graph_us(rot(lambda c: _vllm(kv, bt[c], q[c], lq, P)), args.iters) / copies
            tq = _graph_us(rot(lambda c: _e4m3(kv, bt[c], q[c], lq, L)), args.iters) / copies
            line += f" {tv:9.1f} {tq:9.1f} {tv / t:7.2f}"
        print(line, flush=True)
        del kv, bt, q
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
