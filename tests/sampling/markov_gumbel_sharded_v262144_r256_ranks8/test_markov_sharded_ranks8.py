# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""markov_gumbel_sharded against the teacher-forced reference on 8 GPUs: 1-32 requests x 6 or 8 steps, mixed
temperatures (0, 0.7, 1); every rank draws the same tokens; the cache shard holds the step's logits (a value differs
from the reference only by the bias's last bf16 bit); CUDA graph capture and replay with new inputs per replay."""
import torch
import torch.distributed as dist

from tests.multi_gpu8 import run_on_8_gpus

CASES = [(1, 6), (2, 6), (4, 6), (8, 6), (8, 8), (16, 6), (16, 8), (20, 6), (32, 6), (32, 8)]
GAP = 0.1


def make_inputs(n, k, seed, dev):
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import V

    g = torch.Generator(device=dev).manual_seed(seed)
    r = 64
    base = (torch.randn(n, k, V, device=dev, generator=g) * 2).to(torch.bfloat16)
    anchor = torch.randint(0, V, (n,), device=dev, generator=g)
    idx = torch.randperm(r, device=dev, generator=g)[:n].to(torch.int32)
    pos = torch.randint(1000, 300000, (n, k), device=dev, generator=g)
    temp = torch.ones(r, device=dev)
    temp[idx[0]] = 0.0
    if n > 2:
        temp[idx[1]] = 0.7
    seeds = torch.randint(0, 2**62, (r,), device=dev, generator=g)
    return base, anchor, idx, pos, temp, seeds


def weights(dev):
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import RANK, V

    g = torch.Generator(device=dev).manual_seed(5)
    w1 = (torch.randn(V, RANK, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    w2 = (torch.randn(V, RANK, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    return w1, w2


def check(rank, errors, tag, inp, w1, w2, out, cache):
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import step_reference

    base, anchor, idx, pos, temp, seeds = inp
    n, k = out.shape
    allo = [torch.zeros(n, k, dtype=torch.int64) for _ in range(8)]
    dist.all_gather(allo, out.cpu())
    if any(not torch.equal(a, allo[0]) for a in allo):
        errors.append(f"rank {rank} {tag}: ranks disagree")
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import VS

    for s in range(k):
        prev = anchor if s == 0 else out[:, s - 1]
        y, noised = step_reference(base[:, s], w1, w2, prev, temp[idx.long()], seeds[idx.long()], s, pos[:, s] - 1)
        for r in range(n):
            top = noised[r].topk(2)
            if float(top.values[0] - top.values[1]) > GAP and int(top.indices[0]) != int(out[r, s]):
                errors.append(f"rank {rank} {tag} s={s} r={r}: {int(out[r, s])} != {int(top.indices[0])}")
        ys = y[:, rank * VS:(rank + 1) * VS].float()
        bs = base[:, s, rank * VS:(rank + 1) * VS].float()
        c = cache[idx.long(), s].float()
        # one bf16 ulp of the bias (|bias| <= |base| + |y|) plus one rounding of the sum
        tol = (bs.abs() + ys.abs()) * 2.0**-6
        if bool(((c - ys).abs() > tol).any()):
            errors.append(f"rank {rank} {tag} s={s}: cache differs beyond one bias ulp")


def _eager(rank, errors):
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import VS, make_comm, markov_gumbel_sharded

    dev = torch.device("cuda", rank)
    comm = make_comm(rank, dist.group.WORLD, dev)
    w1, w2 = weights(dev)
    w2s = w2[rank * VS:(rank + 1) * VS].contiguous()
    for i, (n, k) in enumerate(CASES):
        inp = make_inputs(n, k, 10 + i, dev)
        base_l = inp[0][:, :, rank * VS:(rank + 1) * VS].contiguous().view(n * k, VS)
        cache = torch.zeros(64, k, VS, dtype=torch.bfloat16, device=dev)
        out = torch.full((n, k), -1, dtype=torch.int64, device=dev)
        markov_gumbel_sharded(comm, base_l, w1, w2s, *inp[1:], cache, out)
        torch.cuda.synchronize()
        check(rank, errors, f"n={n} k={k}", inp, w1, w2, out, cache)
    dist.barrier()


def test_eager():
    run_on_8_gpus(_eager)


def _graph(rank, errors):
    from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import VS, make_comm, markov_gumbel_sharded

    dev = torch.device("cuda", rank)
    comm = make_comm(rank, dist.group.WORLD, dev)
    w1, w2 = weights(dev)
    w2s = w2[rank * VS:(rank + 1) * VS].contiguous()
    for n, k in ((8, 6), (32, 8)):
        static = [t.clone() for t in make_inputs(n, k, 3, dev)]
        base_l = static[0][:, :, rank * VS:(rank + 1) * VS].contiguous().view(n * k, VS)
        cache = torch.zeros(64, k, VS, dtype=torch.bfloat16, device=dev)
        out = torch.full((n, k), -1, dtype=torch.int64, device=dev)
        markov_gumbel_sharded(comm, base_l, w1, w2s, *static[1:], cache, out)
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            markov_gumbel_sharded(comm, base_l, w1, w2s, *static[1:], cache, out)
        for rep in range(3):
            new = make_inputs(n, k, 500 + rep, dev)
            for t, n_ in zip(static, new):
                t.copy_(n_)
            base_l.copy_(static[0][:, :, rank * VS:(rank + 1) * VS].reshape(n * k, VS))
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            check(rank, errors, f"graph n={n} k={k} rep={rep}", new, w1, w2, out, cache)
    dist.barrier()


def test_graph_replay():
    run_on_8_gpus(_graph)
