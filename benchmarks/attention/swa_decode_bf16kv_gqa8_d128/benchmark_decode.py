# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of ``swa_decode_bf16kv`` on gfx950 as one decode step serves it, KV cold.

One step's metadata (block table, sequence lengths, query starts) is shared by ``--layers`` (48) launches, each with
its own KV cache tensor (only the window's pages mapped, scattered over >= 6.5 MB per layer, > 256 MB MALL in total)
and its own queries; us per launch = graph time / launches, median of 5 rounds of 10 replays. Contexts 30K..300K, page
32 (vLLM's kernel block). ``--baseline`` also times the caller's current path for a sliding-window verify block (the
``unified_attention`` call of vLLM's ROCM_AITER_FA backend, full block table). Each case is checked against
``reference.py`` before timing.
"""

import argparse
import statistics

import torch
from amd_kernels.attention.swa_decode_bf16kv_gqa8_d128 import swa_decode_bf16kv
from amd_kernels.attention.swa_decode_bf16kv_gqa8_d128.reference import D, HG, TOK, check_close, decode_reference

W = 512
PAGE = 32
SM_SCALE = D**-0.5
MIN_PAGES = 400


def timeit_graph(calls, replays=10, rounds=5, warmup=3):
    for c in calls:
        c()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for c in calls:
            c()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(rounds)]
    for _ in range(warmup):
        graph.replay()
    for start, end in events:
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) / (replays * len(calls)) for s, e in events) * 1e3


def make_step(reqs, ql, layers, seed):
    cpu = torch.Generator().manual_seed(seed)
    ctx = torch.randint(30000, 300000, (reqs,), generator=cpu)
    seq = ctx + ql
    win = [(int(s) + PAGE - 1) // PAGE - max(0, int(c) - W + 1) // PAGE for c, s in zip(ctx, seq)]
    pages = max(2 * sum(win), MIN_PAGES) + 1
    bt = torch.zeros((reqs, int((seq.max() + PAGE - 1) // PAGE)), dtype=torch.int32)
    ids = torch.randperm(pages - 1, generator=cpu)[: sum(win)] + 1
    k = 0
    for r in range(reqs):
        lo = max(0, int(ctx[r]) - W + 1) // PAGE
        bt[r, lo:lo + win[r]] = ids[k:k + win[r]].int()
        k += win[r]
    gen = torch.Generator(device="cuda").manual_seed(seed)
    caches = [torch.randn((pages, 1, PAGE, TOK), generator=gen, device="cuda").bfloat16() for _ in range(layers)]
    for c in caches:
        c[0].zero_()  # vLLM's null block
    qs = [(torch.randn((reqs * ql, HG, D), generator=gen, device="cuda") * 1.5).bfloat16() for _ in range(layers)]
    qsl = torch.arange(0, (reqs + 1) * ql, ql, dtype=torch.int32)
    return caches, qs, bt.cuda(), seq.int().cuda(), qsl.cuda(), int(seq.max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ql", type=int, nargs="*", default=[7, 9])
    parser.add_argument("--reqs", type=int, nargs="*", default=[1, 2, 4, 8, 12, 16, 24, 32])
    parser.add_argument("--layers", type=int, default=48)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        raise RuntimeError("requires gfx950")
    if args.baseline:
        from aiter.ops.triton.unified_attention import unified_attention
    with torch.inference_mode():
        for ql in args.ql:
            for reqs in args.reqs:
                caches, qs, bt, seq, qsl, max_seq = make_step(reqs, ql, args.layers, reqs * 100 + ql)
                out = torch.empty((reqs * ql, HG, D), dtype=torch.bfloat16, device="cuda")

                def new(i):
                    swa_decode_bf16kv(qs[i], caches[i], bt, seq, qsl, ql, SM_SCALE, W, True, out)

                def base(i):
                    k, v = caches[i].transpose(1, 2).split(D, dim=-1)
                    unified_attention(q=qs[i], k=k, v=v, out=out, cu_seqlens_q=qsl, max_seqlen_q=ql, seqused_k=seq,
                                      max_seqlen_k=max_seq, softmax_scale=SM_SCALE, causal=True, alibi_slopes=None,
                                      window_size=(W - 1, 0), block_table=bt, softcap=0.0, q_descale=None,
                                      k_descale=None, v_descale=None, sinks=None)

                impls = {"new": new, **({"baseline": base} if args.baseline else {})}
                res = {}
                for name, fn in impls.items():
                    for i in (0, args.layers - 1):
                        fn(i)
                        ref = decode_reference(qs[i], caches[i], bt, seq, qsl, SM_SCALE, W, True)
                        check_close(out, ref, f"{name} ql{ql} R{reqs} layer {i}")
                    res[name] = timeit_graph([lambda i=i, fn=fn: fn(i) for i in range(args.layers)])
                kv = reqs * (W - 1 + ql) * TOK * 2
                line = f"rows {ql} R={reqs:3d} M={reqs * ql:4d}: new {res['new']:6.2f} us ({kv / res['new'] / 1e3:5.0f} GB/s KV)"
                if args.baseline:
                    line += f", baseline {res['baseline']:6.2f} us, x{res['baseline'] / res['new']:.2f}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
