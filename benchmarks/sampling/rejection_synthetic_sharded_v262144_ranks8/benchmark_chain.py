# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Run: torchrun --nproc-per-node 8 benchmarks/sampling/rejection_synthetic_sharded_v262144_ranks8/benchmark_chain.py (needs vLLM).
8-rank verify-path LM head + sampling: vLLM baseline (rocm_unquantized_gemm -> TP all_gather -> Triton
rejection_sample, synthetic) vs the new path (gemm/bf16_n32768_k8192 shuf -> sampling/rejection_synthetic_sharded
(two launches, two 8-rank hand-offs)). Same inputs; tokens compared. GPU time per step = 20 enqueued eager steps / 20
(the host runs ahead), median of 7 rounds, max over ranks; the new path also as a 20-step CUDA graph.
Weights rotated over 2 copies (> MALL)."""
import os, statistics, types
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel, get_tp_group

N, K, V = 32768, 8192, 262144
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
with set_current_vllm_config(VllmConfig()):
    init_distributed_environment(world, rank, "env://", rank, "nccl")
    initialize_model_parallel(tensor_model_parallel_size=world)
tp = get_tp_group()
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as vgemm
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import unconditional_to_conditional_rates
from amd_kernels import warm_up
warm_up.set_auto(False)
from amd_kernels.gemm.bf16_n32768_k8192 import bf16_gemm_n32768_k8192, shuffle_weight
from amd_kernels.sampling.rejection_synthetic_sharded_v262144_ranks8 import make_comm, rejection_sample_sharded

cpu_group = dist.new_group(backend="gloo")
comm = make_comm(rank, cpu_group, dev)
torch.manual_seed(1 + rank)
ws = [(torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16) for _ in range(2)]
wss = [shuffle_weight(w) for w in ws]
MAXR = 64
RATES = {6: [0.85, 0.67, 0.54, 0.38, 0.29, 0.23], 8: [0.85, 0.67, 0.54, 0.38, 0.29, 0.23, 0.15, 0.1]}


def setup(nseq, k):
    m = nseq * (k + 1)
    g = torch.Generator(device=dev); g.manual_seed(7)  # same on every rank (replicated inputs)
    s = types.SimpleNamespace(m=m, k=k, nseq=nseq)
    s.x = [torch.randn(m, K, device=dev, generator=g).to(torch.bfloat16) for _ in range(4)]
    s.draft = (torch.randn(MAXR, k, V, device=dev, generator=g) * 2).to(torch.bfloat16)
    s.dcache = types.SimpleNamespace(values=s.draft, row_mapping=None)
    s.ds = torch.randint(0, V, (m,), device=dev, generator=g)
    s.cu = torch.arange(0, nseq + 1, device=dev, dtype=torch.int32) * (k + 1)
    s.pos = torch.randint(1000, 300000, (m,), device=dev, generator=g)
    s.idx = torch.randperm(MAXR, device=dev, generator=g)[:nseq].to(torch.int32)
    s.eidx = torch.repeat_interleave(s.idx, k + 1)
    s.elp = torch.arange(k + 1, device=dev, dtype=torch.int32).repeat(nseq)
    s.temp = torch.ones(MAXR, device=dev)
    s.seed = torch.randint(0, 2**40, (MAXR,), device=dev, generator=g)
    s.rates = torch.tensor(unconditional_to_conditional_rates(RATES[k]), dtype=torch.float32, device=dev)
    s.out = torch.empty(m, N, dtype=torch.bfloat16, device=dev)
    s.sampled = torch.empty(nseq, k + 1, dtype=torch.int64, device=dev)
    s.ns = torch.empty(nseq, dtype=torch.int32, device=dev)
    return s


def base_step(s, i):
    logits = vgemm(s.x[i % 4], ws[i % 2])
    logits = tp.all_gather(logits, -1)[..., :V]
    return rejection_sample(logits, s.dcache, s.ds, s.cu, s.pos, s.idx, s.eidx, s.elp, s.temp, s.seed, s.k, s.rates)


def new_step(s, i):
    bf16_gemm_n32768_k8192(s.x[i % 4], wss[i % 2], s.out, shuffled=True)
    return rejection_sample_sharded(comm, s.out, s.draft, s.ds, s.pos, s.cu, s.idx, s.temp, s.temp, s.seed, s.rates,
                                    s.sampled, s.ns)


def timeit(fn, iters=20, rounds=7):
    ts = []
    for _ in range(rounds):
        dist.barrier(group=cpu_group)
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for i in range(iters):
            fn(i)
        b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / iters)
    t = torch.tensor([statistics.median(ts)], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def graph_time(s, iters=20, rounds=7):
    new_step(s, 0)
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(iters):
            new_step(s, i)
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    return timeit(lambda i: g.replay() if i == 0 else None, iters=1, rounds=rounds) / iters


def sampler_only(s, fused=True):
    return lambda i: rejection_sample_sharded(comm, s.out, s.draft, s.ds, s.pos, s.cu, s.idx, s.temp, s.temp,
                                              s.seed, s.rates, s.sampled, s.ns, fused=fused)


cases = [(1, 6), (2, 6), (4, 6), (8, 6), (8, 8), (16, 6), (16, 8), (32, 6), (32, 8)]
if rank == 0:
    print("M nseq k | base chain | new chain eager | new chain graph | new gemm | new sampler (1 launch) | new sampler (2 launches) | token mismatch",
          flush=True)
for nseq, k in cases:
    s = setup(nseq, k)
    mism = 0
    for i in range(4):
        a = base_step(s, i)
        b = new_step(s, i)
        torch.cuda.synchronize()
        sa, na = a
        if not torch.equal(na.cpu(), b[1].cpu()):
            mism += 1000
        for r in range(nseq):
            n_ = int(na[r])
            if not torch.equal(sa[r, :n_].cpu(), b[0][r, :n_].cpu()):
                mism += 1
    tb = timeit(lambda i: base_step(s, i))
    tn = timeit(lambda i: new_step(s, i))
    tgr = graph_time(s)
    tg = timeit(lambda i: bf16_gemm_n32768_k8192(s.x[i % 4], wss[i % 2], s.out, shuffled=True))
    ts = timeit(sampler_only(s))
    ts2 = timeit(sampler_only(s, False))
    if rank == 0:
        print(f"{s.m} {nseq} {k} | {tb:.1f} | {tn:.1f} | {tgr:.1f} | {tg:.1f} | {ts:.1f} | {ts2:.1f} | {mism}/{4 * nseq}",
              flush=True)
    del s
    torch.cuda.empty_cache()
dist.barrier()
dist.destroy_process_group()
