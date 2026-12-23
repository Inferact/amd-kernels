# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay timing of the GLM-5.4 sparse MLA decode kernel against AITER's Triton ``sparse_mla_fwd`` (gfx950
fp8_scalar Gluon kernel with ``dot_precision='fp8'`` and the ``extra_kv`` two-loop), K / V cold.

One HIP graph holds ``--copies`` launches, each with its own queries and key lists into pools of more than the 256 MB
MALL; a step has requests of up to 6 decode rows (rows 1..64) or one long-prefix prefill chunk (rows 64..8192). Per
row the main list is the 128-key causal window, the extra list the top-2048 prefix keys, 80% shared inside a request
(the measured overlap of the indexer's selection) and the rest fresh. Per row count the two implementations are timed
A B B A (baseline, this kernel, this kernel, baseline) in two passes; every graph is replayed 10 times per round and
the time of a pass is the minimum over 15 rounds, in us per launch. The first launch is checked against the baseline's
output and its first rows against ``reference.py`` before timing.

    python3 benchmarks/attention/sparse_mla_decode_fp8kv_h64_kv512_rot64/benchmark_decode.py [--rows 1 16 64 8192]
"""

import argparse

import torch
from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd
from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_kv512_rot64 import reference as R
from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_kv512_rot64 import sparse_mla_decode

H, LATENT, ROPE, ROW = 64, 512, 64, 576
SOFTMAX_SCALE = ROW**-0.5
WINDOW, TOPK, SHARE = 128, 2048, 0.8
BLOCK = 64
MAIN_ROWS = 1 << 19  # 288 MB of 576-byte rows
COMP_ROWS = 1 << 20  # 576 MB
Q_SCALE = 0.8
KV_SCALE = 0.9


def e4m3(shape, gen):
    out = torch.empty(shape, dtype=torch.uint8, device="cuda")
    flat = out.view(-1)
    for i in range(0, flat.numel(), 1 << 25):
        n = min(1 << 25, flat.numel() - i)
        flat[i : i + n] = (torch.randn(n, generator=gen, device="cuda") * 1.2).to(torch.float8_e4m3fn).view(torch.uint8)
    return out


def make_launch(rows, gen, main_blk, comp_blk):
    """Arguments of one launch: ``rows`` query rows (6 per request for decode rows, one request for prefill)."""
    cpu = torch.Generator().manual_seed(int(torch.randint(0, 1 << 30, (1,), generator=gen, device="cuda")))
    if rows <= 64:
        lens = [min(6, rows)]
        while sum(lens) < rows:
            lens.append(min(6, rows - sum(lens)))
        ctx = torch.randint(8192, 131072, (len(lens),), generator=cpu)
    else:
        lens = [rows]
        ctx = torch.tensor([131072], dtype=torch.int64)
    b_req = len(lens)
    req = torch.repeat_interleave(torch.arange(b_req), torch.tensor(lens))
    j = torch.cat([torch.arange(n) for n in lens])
    pos = ctx[req] + j
    region = (torch.arange(b_req) * 257 + torch.randint(0, 1000, (b_req,), generator=cpu)) % (MAIN_ROWS // 256 - 1)
    reg = region[req]
    k = torch.arange(WINDOW)
    p_k = pos[:, None] - (WINDOW - 1) + k[None, :]
    keep = p_k >= 0
    mi = ((reg[:, None] * 256 + p_k) % MAIN_ROWS)[keep].int()
    main_n = keep.sum(1).int()
    base = torch.stack([torch.randint(0, TOPK, (TOPK,), generator=cpu) for _ in range(b_req)])[req]
    fresh = (torch.rand((rows, TOPK), generator=cpu) * (pos[:, None] // 2).clamp_min(1)).long()
    sel = torch.where(torch.rand((rows, TOPK), generator=cpu) < SHARE, base, fresh)
    xi = (sel % COMP_ROWS).int().reshape(-1)
    mp = torch.cat([torch.zeros(1, dtype=torch.int64), main_n.cumsum(0)]).int().cuda()
    xp = (torch.arange(rows + 1, dtype=torch.int32, device="cuda") * TOPK)
    return dict(q=e4m3((rows, H, ROW), gen).view(torch.float8_e4m3fn),
                main=main_blk, mp=mp, mi=mi.cuda(), extra=comp_blk, xp=xp, xi=xi.cuda(),
                qs=torch.full((1,), Q_SCALE, device="cuda"), ks=torch.full((1,), KV_SCALE, device="cuda"))


def run_ours(L, out, p_terms):
    sparse_mla_decode(L["q"], L["main"], L["mp"], L["mi"], L["extra"], L["xp"], L["xi"], None, SOFTMAX_SCALE,
                      L["qs"], L["ks"], None, None, None, None, out, p_terms=p_terms)


def run_base(L, out):
    sparse_mla_fwd(L["q"], L["main"], L["mp"], L["mi"], SOFTMAX_SCALE, kv_scale=L["ks"], kv_lora_rank=LATENT,
                   qk_rope_head_dim=ROPE, dot_precision="fp8", q_scale=L["qs"], out=out,
                   extra_kv=L["extra"], extra_indptr=L["xp"], extra_indices=L["xi"], extra_kv_scale=L["ks"])


def time_graph(launches, out, fn, copies, rounds=15, replays=10):
    stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn(launches[0], out)
        with torch.cuda.graph(g, stream=stream):
            for L in launches:
                fn(L, out)
    stream.synchronize()
    times = []
    for _ in range(rounds):
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        for _ in range(replays):
            g.replay()
        en.record()
        torch.cuda.synchronize()
        times.append(st.elapsed_time(en) * 1000.0 / (replays * copies))
    return min(times)


def check(launches, out, copies):
    ours = torch.empty_like(out[: launches[0]["q"].shape[0]])
    base = torch.empty_like(ours)
    run_ours(launches[0], ours, 1)
    run_base(launches[0], base)
    n = min(16, ours.shape[0])
    L = launches[0]
    stride = lambda c: c.stride(0) // ROW if c.dim() == 3 else None
    ref = R.attention_reference(L["q"][:n], Q_SCALE, L["main"], L["mp"][: n + 1], L["mi"][: int(L["mp"][n])],
                                L["extra"], L["xp"][: n + 1], L["xi"][: int(L["xp"][n])], KV_SCALE, None, SOFTMAX_SCALE,
                                stride(L["main"]), stride(L["extra"]))
    R.check_close(ours[:n], ref, "bench vs reference")
    cos = torch.nn.functional.cosine_similarity(ours[: min(256, ours.shape[0])].float().flatten(1),
                                               base[: min(256, base.shape[0])].float().flatten(1), dim=1)
    return cos.min().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 8192])
    ap.add_argument("--p-terms", type=int, default=1, choices=(1, 2))
    args = ap.parse_args()
    gen = torch.Generator(device="cuda").manual_seed(0)
    main_pool = e4m3((MAIN_ROWS, ROW), gen).view(-1, BLOCK, ROW)
    comp_pool = e4m3((COMP_ROWS, ROW), gen).view(-1, BLOCK, ROW)
    main_blk, comp_blk = main_pool.view(torch.float8_e4m3fn), comp_pool.view(torch.float8_e4m3fn)
    for rows in args.rows:
        copies = 32 if rows <= 64 else (8 if rows <= 1024 else (4 if rows <= 4096 else 2))
        launches = [make_launch(rows, gen, main_blk, comp_blk) for _ in range(copies)]
        out = torch.empty((rows, H, LATENT), dtype=torch.bfloat16, device="cuda")
        cos = check(launches, out, copies)
        res = {}
        for name, fn in (("base", run_base), ("ours", lambda L, o: run_ours(L, o, args.p_terms))):
            t1 = time_graph(launches, out, fn, copies)
            t2 = time_graph(launches, out, fn, copies)
            res[name] = min(t1, t2)
        print(f"rows={rows:5d} copies={copies:2d} cos={cos:.6f} base={res['base']:7.1f}us "
              f"ours={res['ours']:7.1f}us speedup={res['base'] / res['ours']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
