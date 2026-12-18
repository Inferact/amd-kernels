# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight ranks: ``VocabTable.map_shards`` over the fp32 [32768, 8192] vocabulary shards gives the replicated table's
result bit for bit (and the reference's), eager and in graph replay with changing ids; ``close`` is collective."""
import torch
import torch.distributed as dist

from tests.multi_gpu import run_on_gpus

H, V, EPS = 8192, 262144, 1e-12


def body(rank, errors):
    from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
        VocabTable,
        vocab_embed_rmsnorm,
        vocab_embed_rmsnorm_reference,
    )

    dev = torch.device("cuda", rank)
    g = torch.Generator(device=dev).manual_seed(3)
    full = torch.randn(V, H, device=dev, generator=g) * 0.02
    w = 1 + 0.1 * torch.randn(H, device=dev, generator=g)
    sv = V // 8
    shard = full[rank * sv:(rank + 1) * sv].clone()
    peer = VocabTable.map_shards(shard, rank, dist.group.WORLD)
    local = VocabTable(full)
    for m in (1, 7, 72, 288, 2048):
        for dtype in (torch.int32, torch.int64):
            ids = torch.randint(-2, V + 2, (m,), device=dev, dtype=dtype)
            a = vocab_embed_rmsnorm(ids, peer, w, EPS)
            b = vocab_embed_rmsnorm(ids, local, w, EPS)
            r = vocab_embed_rmsnorm_reference(full, ids, w, EPS)
            torch.cuda.synchronize()
            if not (torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[0], r[0])):
                errors.append(f"rank {rank} m {m} {dtype}: peer != local / reference")
    m = 144
    ids = torch.randint(0, V, (m,), device=dev)
    res = torch.empty(m, H, device=dev)
    out = torch.empty(m, H, device=dev, dtype=torch.bfloat16)
    vocab_embed_rmsnorm(ids, peer, w, EPS, residual=res, out=out)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        vocab_embed_rmsnorm(ids, peer, w, EPS, residual=res, out=out)
    for i in range(3):
        ids.copy_(torch.randint(0, V, (m,), device=dev))
        res.fill_(float("nan"))
        gr.replay()
        e = vocab_embed_rmsnorm(ids, local, w, EPS)
        torch.cuda.synchronize()
        if not (torch.equal(res, e[0]) and torch.equal(out, e[1])):
            errors.append(f"rank {rank}: graph replay {i} mismatch")
    peer.close()


def test_peer_matches_replicated():
    run_on_gpus(body, world=8)
