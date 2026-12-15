# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight ranks, one row count per process set: graph replay over distinct id batches, MAX over ranks, median of
alternated rounds, us per call.

Stock (the served path at TP8): masked lookup in this rank's fp32 vocabulary shard (Inductor-compiled), the
all-reduce of the fp32 rows (AITER custom all-reduce up to 16 MiB, else RCCL), the compiled fp32 RMSNorm to bf16.
New: ``vocab_embed_rmsnorm`` on a replicated table (``local``) or on the eight mapped shards (``peer``).

``PYTHONPATH=. python3 benchmarks/embedding/vocab_embed_rmsnorm_f32_h8192/benchmark_embed.py --rows 7 72 288 16384``
"""
import argparse
import contextlib
import json
import statistics

import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 128
import torch.distributed as dist

H, V, EPS = 8192, 262144, 1e-12
CA_MAX = 16 * 1024 * 1024


def worker(rank, errors, m, rounds):
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from amd_kernels import warm_up
    from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import VocabTable, vocab_embed_rmsnorm

    warm_up.set_auto(False)
    dev = torch.device("cuda", rank)
    world = dist.get_world_size()
    sv = V // world
    g = torch.Generator(device=dev).manual_seed(1)
    full = torch.randn(V, H, device=dev, generator=g) * 0.02  # identical on every rank
    shard = full[rank * sv:(rank + 1) * sv].clone()
    w = 1 + 0.1 * torch.randn(H, device=dev, generator=g)
    nccl = dist.new_group(backend="nccl")
    ca = CustomAllreduce(group=dist.group.WORLD, device=dev, max_size=CA_MAX)
    local = VocabTable(full)
    peer = VocabTable.map_shards(shard, rank, dist.group.WORLD)
    n = max(4, min(50, int(2e9 // (m * H * 4 * 3))))
    ids = [torch.randint(0, V, (m,), device=dev, generator=g) for _ in range(n)]
    lo = rank * sv

    @torch.compile(dynamic=False)
    def masked_lookup(i):
        ok = (i >= lo) & (i < lo + sv)
        rows = torch.nn.functional.embedding((i - lo) * ok, shard)
        return rows.masked_fill(~ok.unsqueeze(-1), 0)

    @torch.compile(dynamic=False)
    def norm(x):
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w).to(torch.bfloat16)

    use_ca = m * H * 4 <= CA_MAX

    def allreduce(x):
        if use_ca:
            return ca.custom_all_reduce(x)
        dist.all_reduce(x, group=nccl)
        return x

    def stock(i):
        r = allreduce(masked_lookup(ids[i]))
        return r, norm(r)

    res = [torch.empty(m, H, device=dev) for _ in range(n)]
    outs = [torch.empty(m, H, device=dev, dtype=torch.bfloat16) for _ in range(n)]

    def new_local(i):
        return vocab_embed_rmsnorm(ids[i], local, w, EPS, residual=res[i], out=outs[i])

    def new_peer(i):
        return vocab_embed_rmsnorm(ids[i], peer, w, EPS, residual=res[i], out=outs[i])

    a, b = stock(0)
    c, d = new_local(0)
    ok = torch.equal(a, c) and (b.float() - d.float()).abs().max().item() <= 2 ** -6 * b.float().abs().max().item()
    e, f = new_peer(0)
    ok = ok and torch.equal(a, e) and torch.equal(d, f)
    if not ok:
        errors.append(f"rank {rank} m {m}: mismatch")
    torch.cuda.synchronize()
    graphs = []
    for name, fn in (("stock", stock), ("local", new_local), ("peer", new_peer)):
        gr = torch.cuda.CUDAGraph()
        cm = ca.capture() if (name == "stock" and use_ca) else contextlib.nullcontext()
        with cm, torch.cuda.graph(gr):
            for i in range(n):
                fn(i)
        graphs.append(gr)
    for gr in graphs:
        gr.replay()
    torch.cuda.synchronize()
    ts = [[] for _ in graphs]
    for r in range(rounds):
        for k in range(len(graphs)) if r % 2 == 0 else range(len(graphs) - 1, -1, -1):
            dist.barrier()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            for _ in range(5):
                graphs[k].replay()
            e1.record()
            e1.synchronize()
            ts[k].append(e0.elapsed_time(e1) * 1e3 / (5 * n))
    every = [None] * world
    dist.all_gather_object(every, ts)
    if rank == 0:
        med = [statistics.median([max(v[k][r] for v in every) for r in range(rounds)]) for k in range(len(graphs))]
        byts = m * H * (4 + 4 + 2)
        print(json.dumps(dict(rows=m, sets=n, allreduce="custom" if use_ca else "rccl", stock_us=round(med[0], 2),
                              local_us=round(med[1], 2), peer_us=round(med[2], 2),
                              local_TBps=round(byts / med[1] / 1e6, 2), ok=ok)), flush=True)
    peer.close()
    ca.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", type=int, default=[7, 14, 28, 56, 72, 112, 144, 224, 288, 2048, 8192, 16384])
    p.add_argument("--rounds", type=int, default=7)
    a = p.parse_args()
    from tests.multi_gpu import run_on_gpus

    for m in a.rows:
        run_on_gpus(worker, m, a.rounds, world=8)
