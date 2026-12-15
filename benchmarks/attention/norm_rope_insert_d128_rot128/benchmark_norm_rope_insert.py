# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``kv_norm_rope_insert_multilayer`` (d128) vs vLLM's eager context store, CUDA graph replay, us per call.

Stock: ``permute().contiguous()``, grouped ``rms_norm``, ``positions.repeat`` + ``rotary_embedding``, 5 x
``triton_reshape_and_cache_flash``. Floor: one ``copy_`` of the same bytes (read kv rows, write the cache rows).
Inputs rotate over enough sets to exceed the 256 MB last-level cache.
"""

import argparse

import torch

from amd_kernels.attention.norm_rope_insert_d128_rot128.kv_norm_rope_insert_multilayer import (
    kv_norm_rope_insert_multilayer,
)

D, L, EPS = 128, 5, 1e-12


CALLS = 20  # calls a graph, cycling over the input sets (amortizes the graph launch)


def timed(fns, iters):
    """Median us per call over ``iters`` replays of one graph of CALLS calls."""
    for f in fns:
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(CALLS):
            fns[i % len(fns)]()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / CALLS)
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[7, 72, 288, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--page", type=int, default=16)
    ap.add_argument("--nkv", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    from vllm import _custom_ops as ops
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    nkv, page = args.nkv, args.page
    cs = torch.randn(400_000, D, device="cuda").bfloat16()
    w = (1 + 0.1 * torch.randn(L, D, device="cuda")).bfloat16()
    one = torch.ones((), dtype=torch.float32, device="cuda")
    print(f"nkv={nkv} page={page}\nrows | stock us | ours us | floor (copy) us | speedup | ours GB/s")
    for n in args.rows:
        row_b = L * 2 * nkv * D * 2
        sets = max(1, min(16, (512 << 20) // (2 * n * row_b)))
        n_pages = (n + page - 1) // page + 1
        ins = []
        for s in range(sets):
            kv = torch.randn(n, L * 2 * nkv * D, device="cuda").bfloat16()
            pos = torch.randint(0, 400_000, (n,), device="cuda")
            slots = torch.randperm(n_pages * page, device="cuda")[:n]
            caches = [torch.zeros(n_pages, nkv, page, 2 * D, dtype=torch.bfloat16, device="cuda") for _ in range(L)]
            ins.append((kv, pos, slots, caches))

        def stock(kv, pos, slots, caches):
            n = kv.shape[0]
            all_kv = kv.view(n, L, 2, nkv, D).permute(2, 1, 0, 3, 4).contiguous()
            all_k, all_v = all_kv[0], all_kv[1]
            k_n = torch.empty_like(all_k)
            ops.rms_norm(k_n, all_k, w, EPS)
            ops.rotary_embedding(pos.repeat(L), k_n.view(L * n, -1), None, D, cs, True)
            for i in range(L):
                kc, vc = caches[i].transpose(1, 2).split(D, dim=-1)
                triton_reshape_and_cache_flash(k_n[i], all_v[i], kc, vc, slots, "auto", one, one)

        def ours(kv, pos, slots, caches):
            kv_norm_rope_insert_multilayer(kv, pos, w, cs, caches, [slots] * L, eps=EPS)

        dst = [torch.empty_like(x[0]) for x in ins]
        t_s = timed([lambda x=x: stock(*x) for x in ins], args.iters)
        t_o = timed([lambda x=x: ours(*x) for x in ins], args.iters)
        t_f = timed([lambda x=x, d=d: d.copy_(x[0]) for x, d in zip(ins, dst)], args.iters)
        print(f"{n} | {t_s:.1f} | {t_o:.1f} | {t_f:.1f} | {t_s / t_o:.2f}x | {2 * n * row_b / t_o / 1e3:.0f}",
              flush=True)


if __name__ == "__main__":
    main()
