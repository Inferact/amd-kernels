# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""rejection_sample_sharded against reference.py on 8 GPUs: the served verify batches (1-32 requests x 7 or 9 rows),
mixed temperatures (0, 0.7, 1), placeholder drafts and one-row requests, both draft-cache widths; every rank returns
the same tokens; CUDA graph capture and replay with new inputs per replay."""
import torch
import torch.distributed as dist

from tests.multi_gpu8 import run_on_8_gpus

CASES = [(1, 6), (2, 6), (4, 6), (8, 6), (8, 8), (16, 6), (16, 8), (32, 6), (32, 8), (5, 8), (64, 6)]
MARGIN = 1e-3


def make_inputs(nseq, k, seed, dev, mixed=True):
    from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import V

    g = torch.Generator(device=dev).manual_seed(seed)
    gc = torch.Generator().manual_seed(seed)
    r = 64
    counts = [k + 1] * nseq
    if mixed and nseq >= 4:
        counts[1] = 1  # a request without drafts (bonus row only)
        counts[2] = 3  # a request with fewer drafts
    cu = torch.tensor([0] + counts, dtype=torch.int32).cumsum(0).to(torch.int32)
    m = int(cu[-1])
    logits = (torch.randn(m, V, device=dev, generator=g) * 2.0).to(torch.bfloat16)
    slots = torch.randperm(r, generator=gc)[:nseq].to(torch.int32)
    draft = torch.zeros(r, k, V, dtype=torch.bfloat16, device=dev)
    for b in range(nseq):
        for j in range(counts[b] - 1):
            draft[slots[b], j] = (logits[cu[b] + j].float() + torch.randn(V, device=dev, generator=g) * 1.5).bfloat16()
    ds = torch.randint(0, V, (m,), device=dev, generator=g)
    if mixed and nseq >= 2:
        ds[int(cu[0]) + 2] = -1  # a placeholder draft in request 0
    pos = torch.randint(1000, 300000, (m,), device=dev, generator=g)
    temp = torch.ones(r, dtype=torch.float32, device=dev)
    if mixed:
        temp[slots[nseq // 2]] = 0.0
        temp[slots[nseq - 1]] = 0.7
    dtemp = temp.clone()
    seeds = torch.randint(0, 2**62, (r,), device=dev, generator=g)
    rates = torch.tensor([0.9, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5][:k], dtype=torch.float32, device=dev)
    return logits, draft, ds, pos, cu.to(dev), slots.to(dev), temp, dtemp, seeds, rates


def _check(rank, errors, tag, out, ns, ref):
    sampled, num, margin = ref
    s, n = out[0].cpu(), out[1].cpu()
    if not torch.equal(n, num):
        errors.append(f"rank {rank} {tag}: num_sampled {n.tolist()} != {num.tolist()}")
        return
    ok = margin > MARGIN
    for b in range(s.shape[0]):
        if ok[b] and not torch.equal(s[b], sampled[b]):
            errors.append(f"rank {rank} {tag} req {b}: {s[b].tolist()} != {sampled[b].tolist()} (margin {margin[b]})")
    allr = [torch.zeros_like(s) for _ in range(8)]
    dist.all_gather(allr, s)
    if any(not torch.equal(a, allr[0]) for a in allr):
        errors.append(f"rank {rank} {tag}: ranks disagree")


def _eager(rank, errors):
    from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import (
        VS, make_comm, rejection_sample_sharded, rejection_sample_sharded_reference,
    )

    dev = torch.device("cuda", rank)
    comm = make_comm(rank, dist.group.WORLD, dev)
    for i, (nseq, k) in enumerate(CASES):
        for full in (True, False):
            inp = make_inputs(nseq, k, 100 + i, dev)
            logits, draft = inp[0], inp[1]
            shard = logits[:, rank * VS:(rank + 1) * VS].contiguous()
            dl = draft if full else draft[:, :, rank * VS:(rank + 1) * VS].contiguous()
            out = rejection_sample_sharded(comm, shard, dl, *inp[2:])
            torch.cuda.synchronize()
            ref = rejection_sample_sharded_reference(*inp)
            _check(rank, errors, f"nseq={nseq} k={k} full={full}", out, None, ref)
    dist.barrier()


def test_eager():
    run_on_8_gpus(_eager)


def _graph(rank, errors):
    from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import (
        VS, make_comm, rejection_sample_sharded, rejection_sample_sharded_reference,
        warmup_rejection_sample_sharded,
    )

    dev = torch.device("cuda", rank)
    comm = make_comm(rank, dist.group.WORLD, dev)
    warmup_rejection_sample_sharded(comm, True)
    for nseq, k in ((8, 6), (32, 8)):
        static = [t.clone() for t in make_inputs(nseq, k, 7, dev, mixed=False)]
        shard = static[0][:, rank * VS:(rank + 1) * VS].contiguous()
        outs = []
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(3):
                outs.append(rejection_sample_sharded(comm, shard, *static[1:]))
        for rep in range(4):
            new = make_inputs(nseq, k, 1000 + rep, dev, mixed=False)
            for t, n_ in zip(static, new):
                t.copy_(n_)
            shard.copy_(static[0][:, rank * VS:(rank + 1) * VS])
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            torch.cuda.synchronize()
            ref = rejection_sample_sharded_reference(*new)
            for j, out in enumerate(outs):
                _check(rank, errors, f"graph nseq={nseq} k={k} rep={rep} call={j}", out, None, ref)
    dist.barrier()


def test_graph_replay():
    run_on_8_gpus(_graph)
