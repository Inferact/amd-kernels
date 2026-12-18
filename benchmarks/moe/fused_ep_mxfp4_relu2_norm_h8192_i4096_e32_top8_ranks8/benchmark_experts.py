# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fused expert-parallel MoE, graph replay of distinct calls on 2 / 4 / 8 GPUs (one process per GPU, ``torchrun``).

``torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_experts.py``.
``--ninputs`` calls on distinct tokens and routes, one CUDA graph each (``--chain`` calls per graph), replayed back to
back; us per call = max over the ranks; the rounds run A B ... B A over the route kinds (uniform, Zipf 1.2, all routes
on rank 0, every route on the token's own rank) and then over per-rank token counts (``--imb``: one rank with T, the
others T / 8; or T (r + 1) / 8). The weights (1 GB per rank) are shared by all calls and exceed the last-level cache.

``--w2-rows on``: w2 in the row layout of ``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8`` (``ExpertWeights.w2_rows``);
``both``: the two layouts of the same weights as arms of the same rounds (A B ... B A over route x layout).

``--baseline``: the staged path a DP + EP deployment runs without it (vLLM's all-gather / reduce-scatter EP): RCCL
all-gather of the bf16 rows, ids and weights, this rank's experts on every gathered token
(``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``, routes of other ranks masked), RCCL reduce-scatter of the outputs.
"""
import argparse
import dataclasses
import json
import os

import torch
import torch.distributed as dist

EPR, TOPK, H, I = 32, 8, 8192, 4096
EPS = 1e-12


def make_weights(rank, dev, w2_rows=False):
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import ExpertWeights

    g = torch.Generator(device=dev).manual_seed(9000 + rank)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    w = ExpertWeights.from_row_major(rnd(0, 256, (EPR, I, H // 2)), rnd(115, 121, (EPR, I, H // 32)),
                                     rnd(0, 256, (EPR, H, I // 2)), rnd(115, 121, (EPR, H, I // 32)))
    if w2_rows:
        from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.host import w2_shuffled_to_rows_

        w2_shuffled_to_rows_(w.w2)
        w = dataclasses.replace(w, w2_rows=True)
    return w


def make_norm_scale(world, dev):
    g = torch.Generator(device=dev).manual_seed(4242)
    return torch.rand((EPR * world, H), device=dev, generator=g) * 2 + 0.1


class Staged:
    """All-gather, this rank's experts on every token, reduce-scatter (the baseline)."""

    def __init__(self, rank, world, group, dev, w):
        from amd_kernels.moe import mxfp4_relu2_norm_h8192_i4096_e32_top8 as single

        self.single, self.rank, self.world, self.group, self.dev, self.w = single, rank, world, group, dev, w

    def __call__(self, x, ws, ids, norm_scale_local):
        n = x.shape[0]
        gx = torch.empty((n * self.world, H), dtype=x.dtype, device=self.dev)
        gw = torch.empty((n * self.world, TOPK), dtype=ws.dtype, device=self.dev)
        gi = torch.empty((n * self.world, TOPK), dtype=ids.dtype, device=self.dev)
        dist.all_gather_into_tensor(gx, x, group=self.group)
        dist.all_gather_into_tensor(gw, ws, group=self.group)
        dist.all_gather_into_tensor(gi, ids, group=self.group)
        local = gi - self.rank * EPR
        local = torch.where((local >= 0) & (local < EPR), local, -1)
        out = torch.empty_like(gx)
        step = self.single.host.MAX_TOKENS
        for s in range(0, gx.shape[0], step):
            self.single.mxfp4_experts(gx[s:s + step], None, self.w, gw[s:s + step], local[s:s + step],
                                      norm_scale_local, EPS, out=out[s:s + step])
        res = torch.empty_like(x)
        dist.reduce_scatter_tensor(res, out, group=self.group)
        return res


def make_inputs(n_tokens, route, rank, world, dev, n, seed):
    """``n`` distinct (tokens, route weights, ids): ``uniform`` | ``zipf`` | ``hot`` | ``local``."""
    experts = EPR * world
    xs, ws, ids = [], [], []
    for i in range(n):
        g = torch.Generator(device=dev).manual_seed(seed + 1000 * rank + i)
        x = torch.randn(n_tokens, H, dtype=torch.bfloat16, device=dev, generator=g)
        s = torch.randn(n_tokens, experts, dtype=torch.float32, device=dev, generator=g)
        if route == "zipf":
            perm = torch.randperm(experts, device=dev, generator=torch.Generator(device=dev).manual_seed(4242))
            logp = torch.empty(experts, device=dev)
            logp[perm] = -1.2 * torch.log(torch.arange(1, experts + 1, device=dev).float())
            u = torch.rand(n_tokens, experts, device=dev, generator=g).clamp_(1e-9, 1 - 1e-9)
            s = logp - torch.log(-torch.log(u))
        elif route == "hot":
            s[:, EPR:] -= 1e4
        elif route == "local":
            s[:, : rank * EPR] -= 1e4
            s[:, (rank + 1) * EPR:] -= 1e4
        v, idx = torch.topk(s, TOPK, dim=-1)
        xs.append(x)
        ws.append(torch.softmax(v, -1).contiguous())
        ids.append(idx.to(torch.int32).contiguous())
    return xs, ws, ids


def barrier():
    torch.cuda.synchronize()
    dist.barrier()


def timed(graphs, reps, dev, world, calls_per_graph):
    barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        for g in graphs:
            g.replay()
    end.record()
    torch.cuda.synchronize()
    us = torch.tensor(start.elapsed_time(end) * 1000.0 / (reps * len(graphs) * calls_per_graph), dtype=torch.float64,
                      device=dev)
    per_rank = [torch.zeros_like(us) for _ in range(world)]
    dist.all_gather(per_rank, us)
    per_rank = [x.item() for x in per_rank]
    return max(per_rank), sum(per_rank) / world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", default="1,16,32,64,128,192,384,512,768")
    parser.add_argument("--routes", default="uniform,zipf,hot")
    parser.add_argument("--ninputs", type=int, default=100)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--chain", type=int, default=1)
    parser.add_argument("--imb", default="")
    parser.add_argument("--imb-tokens", default="192,384")
    parser.add_argument("--mxfp8", action="store_true", help="MXFP8 rows instead of bf16")
    parser.add_argument("--hint", type=float, default=0, help="rows_hint = hint x the rank's token count")
    parser.add_argument("--hint-from", choices=("own", "mean", "max"), default="own",
                        help="the token count --hint scales: the rank's, or the mean / max over the ranks")
    parser.add_argument("--baseline", action="store_true", help="the staged all-gather / reduce-scatter path")
    parser.add_argument("--fp8-return", action="store_true", help="expert outputs travel back as MXFP8")
    parser.add_argument("--w2-rows", choices=("off", "on", "both"), default="off",
                        help="w2 in the row layout; both: the two layouts as arms of the same rounds")
    parser.add_argument("--rounds", type=int, default=1, help="A B ... B A rounds")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import ExpertParallel
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.reference import quantize_mxfp8

    layouts = {"off": [False], "on": [True], "both": [False, True]}[args.w2_rows]
    wts = {lay: make_weights(rank, dev, lay) for lay in layouts}
    w = wts[layouts[0]]
    ns = make_norm_scale(world, dev)
    if args.baseline:
        from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights as SingleWeights

        g = torch.Generator(device=dev).manual_seed(9000 + rank)

        def rnd(lo, hi, shape):
            return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

        sw = SingleWeights.from_row_major(rnd(0, 256, (EPR, I, H // 2)), rnd(115, 121, (EPR, I, H // 32)),
                                          rnd(0, 256, (EPR, H, I // 2)), rnd(115, 121, (EPR, H, I // 32)))
        staged = Staged(rank, world, dist.new_group(backend="nccl"), dev, sw)
        ns_local = ns[rank * EPR:(rank + 1) * EPR].contiguous()
        del w, wts
        layouts = [False]
    else:
        ep = ExpertParallel(rank, world, dist.group.WORLD, dev)
    scenarios = [(str(t), [t] * world) for t in map(int, args.tokens.split(",")) if t]
    for t in [int(v) for v in args.imb_tokens.split(",") if v]:
        for kind in [k for k in args.imb.split(",") if k]:
            if kind == "onehot":
                counts = [t] + [max(1, t // 8)] * (world - 1)
            elif kind == "solo":  # one rank's prefill chunk, the others idle (DP serving)
                counts = [t] + [0] * (world - 1)
            else:
                counts = [max(1, t * (r + 1) // world) for r in range(world)]
            scenarios.append((f"imb_{kind}_{t}", counts))
    results = []
    for label, counts in scenarios:
        routes = args.routes.split(",") if not label.startswith("imb_") else ["uniform"]
        graphs = {}
        for route, lay in [(r, lay) for r in routes for lay in layouts]:
            if not args.baseline:
                w = wts[lay]
            xs, ws, ids = make_inputs(counts[rank], route, rank, world, dev, args.ninputs, 5000)
            base = {"own": counts[rank], "mean": -(-sum(counts) // world), "max": max(counts)}[args.hint_from]
            hint = int(args.hint * base) or None
            q = None
            if args.baseline:

                def call(i, xs=xs, ws=ws, ids=ids):
                    return staged(xs[i], ws[i], ids[i], ns_local)
            elif args.mxfp8:
                q = [quantize_mxfp8(x) for x in xs]

                def call(i, q=q, ws=ws, ids=ids, hint=hint, w=w):
                    return ep(q[i][0], q[i][1], w, ws[i], ids[i], ns, EPS, rows_hint=hint, fp8_return=args.fp8_return)
            else:

                def call(i, xs=xs, ws=ws, ids=ids, hint=hint, w=w):
                    return ep(xs[i], None, w, ws[i], ids[i], ns, EPS, rows_hint=hint, fp8_return=args.fp8_return)
            barrier()
            call(0)
            barrier()
            gs = []
            for first in range(0, args.ninputs, args.chain):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=torch.cuda.Stream()):
                    for i in range(first, min(first + args.chain, args.ninputs)):
                        call(i)
                gs.append(g)
            barrier()
            for g in gs[:10]:
                g.replay()
            barrier()
            graphs[route, lay] = (gs, (xs, q, ws, ids))
        arms = list(graphs)
        samples = {a: [] for a in arms}
        for _ in range(args.rounds):
            for a in arms + arms[::-1]:
                samples[a].append(timed(graphs[a][0], args.reps, dev, world, args.chain))
        for r, lay in arms:
            record = {"tokens": label, "counts": counts, "route": r, "w2_rows": lay,
                      "us_max": [x[0] for x in samples[r, lay]], "us_mean": [x[1] for x in samples[r, lay]]}
            if rank == 0:
                results.append(record)
                print(json.dumps(record), flush=True)
        del graphs
        barrier()
    if rank == 0 and args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
