# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fused expert-parallel MoE, graph replay of distinct calls on 2 / 4 / 8 GPUs (one process per GPU, ``torchrun``).

``torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py``.
``--ninputs`` calls on distinct tokens and routes, one CUDA graph each (``--chain`` calls per graph), replayed back to
back; us per call = max over the ranks; the rounds run A B ... B A over the route kinds (uniform, Zipf 1.2, all routes
on rank 0, every route on the token's own rank) and then over per-rank token counts (``--imb``: one rank with T, the
others T / 8; or T (r + 1) / 8). The weights (0.9 GB per rank) are shared by all calls and exceed the last-level cache.
``--shared``: a pool with the FP8 shared expert (MXFP8 rows); every case runs as two arms, the routed experts alone
(``w.routed()``) and with the shared expert in the launch (where ``runs_shared_expert`` holds). ``--epr``: local experts
per rank; ``--fp8-return`` / ``--fp4-dispatch``: an ``ExpertParallel(fp8_return=True)`` /
``(fp4_dispatch=True)`` pool (the MXFP4 dispatch needs a rows hint above ``host.FP4_DISPATCH_HINT``: ``--hint``);
``--fp4-gemm2``: and ``fp4_gemm2``; ``--reg-epilogue`` / ``--record-decode``: and those options.
"""
import argparse
import json
import os

import torch
import torch.distributed as dist

EPR, TOPK, H, I = 48, 6, 5120, 2304


def make_weights(rank, dev, shared=False, epr=EPR):
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import ExpertWeights

    g = torch.Generator(device=dev).manual_seed(9000 + rank)

    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)

    def fp8(shape):  # e4m3 codes without NaN
        c = rnd(0, 255, shape)
        return torch.where((c & 0x7F) == 0x7F, c ^ 1, c).view(torch.float8_e4m3fn)

    se = (fp8((2 * I, H)), rnd(110, 116, (2 * I // 32, H // 32)), fp8((H, I)), rnd(110, 116, (H // 32, I // 32)))
    return ExpertWeights.from_row_major(rnd(0, 256, (epr, 2 * I, H // 2)), rnd(120, 125, (epr, 2 * I, H // 32)),
                                        rnd(0, 256, (epr, H, I // 2)), rnd(120, 125, (epr, H, I // 32)),
                                        shared_expert=se if shared else None)


def make_inputs(n_tokens, route, rank, world, dev, n, seed, epr=EPR):
    """``n`` distinct (tokens, route weights, ids): ``uniform`` | ``zipf`` | ``hot`` | ``local``."""
    experts = epr * world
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
            s[:, epr:] -= 1e4
        elif route == "local":
            s[:, : rank * epr] -= 1e4
            s[:, (rank + 1) * epr:] -= 1e4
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
    parser.add_argument("--shared", action="store_true", help="FP8 shared expert pool: routed / routed + shared arms")
    parser.add_argument("--epr", type=int, default=EPR, help="local experts per rank")
    parser.add_argument("--fp8-return", action="store_true", help="ExpertParallel(fp8_return=True)")
    parser.add_argument("--fp4-dispatch", action="store_true", help="ExpertParallel(fp4_dispatch=True)")
    parser.add_argument("--fp4-gemm2", action="store_true", help="ExpertParallel(fp4_gemm2=True), with --fp4-dispatch")
    parser.add_argument("--reg-epilogue", action="store_true", help="ExpertParallel(reg_epilogue=True)")
    parser.add_argument("--record-decode", action="store_true", help="ExpertParallel(record_decode=True)")
    parser.add_argument("--early-claims", action="store_true", help="ExpertParallel(early_claims=True)")
    parser.add_argument("--mixed-blocks", action="store_true", help="ExpertParallel(mixed_blocks=True)")
    parser.add_argument("--shared-split", action="store_true", help="ExpertParallel(shared_split=True), with --shared")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import ExpertParallel
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8.reference import quantize_mxfp8

    w = make_weights(rank, dev, args.shared, args.epr)
    ep = ExpertParallel(rank, world, dist.group.WORLD, dev, epr=args.epr, shared_expert=args.shared,
                        fp8_return=args.fp8_return, fp4_dispatch=args.fp4_dispatch, shared_split=args.shared_split,
                        fp4_gemm2=args.fp4_gemm2, reg_epilogue=args.reg_epilogue, record_decode=args.record_decode,
                        early_claims=args.early_claims, mixed_blocks=args.mixed_blocks)
    args.mxfp8 = args.mxfp8 or args.shared
    scenarios = [(str(t), [t] * world) for t in map(int, args.tokens.split(",")) if t]
    for t in [int(v) for v in args.imb_tokens.split(",") if v]:
        for kind in [k for k in args.imb.split(",") if k]:
            counts = [t] + [max(1, t // 8)] * (world - 1) if kind == "onehot" else [
                max(1, t * (r + 1) // world) for r in range(world)]
            scenarios.append((f"imb_{kind}_{t}", counts))
    results = []
    for label, counts in scenarios:
        routes = args.routes.split(",") if not label.startswith("imb_") else ["uniform"]
        hint = int(args.hint * counts[rank]) or None
        if args.shared:  # (route, arm) cases; the ranks decide on the shared expert alike only with equal counts
            on = ep.runs_shared_expert(w, counts[rank], hint)
            routes = [(r, arm) for r in routes for arm in (("routed", "shared") if on else ("routed",))]
        graphs = {}
        for route in routes:
            wc = w
            if args.shared:
                route_kind, arm = route
                wc = w if arm == "shared" else w.routed()
            else:
                route_kind = route
            xs, ws, ids = make_inputs(counts[rank], route_kind, rank, world, dev, args.ninputs, 5000, args.epr)
            if args.mxfp8:
                q = [quantize_mxfp8(x) for x in xs]

                def call(i, q=q, ws=ws, ids=ids, hint=hint, wc=wc):
                    return ep(q[i][0], q[i][1], wc, ws[i], ids[i], rows_hint=hint)
            else:

                def call(i, xs=xs, ws=ws, ids=ids, hint=hint):
                    return ep(xs[i], None, w, ws[i], ids[i], rows_hint=hint)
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
            graphs[route] = (gs, (xs, ws, ids, q if args.mxfp8 else None))  # what the graphs read stays alive
        samples = {r: [] for r in routes}
        for r in routes + routes[::-1]:
            samples[r].append(timed(graphs[r][0], args.reps, dev, world, args.chain))
        for r in routes:
            record = {"tokens": label, "counts": counts, "route": r if not args.shared else r[0],
                      "us_max": [x[0] for x in samples[r]], "us_mean": [x[1] for x in samples[r]]}
            if args.shared:
                record["arm"] = r[1]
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
