# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Run: torchrun --nproc-per-node 8 benchmarks/sampling/markov_gumbel_sharded_v262144_r256_ranks8/benchmark_draft.py (needs vLLM).
8-rank draft-side LM head + Markov probabilistic sampling: vLLM baseline (rocm_unquantized_gemm -> all_gather ->
k x [markov_w1 lookup, bias = rocm_unquantized_gemm(embed, markov_w2 replicated [262144, 256]), gumbel_sample (bias
fused, bf16 cache [64, k, V])]) vs new (gemm/bf16_n32768_k8192 local shard -> sampling/markov_gumbel_sharded (k
launches, w2 shard [32768, 256], cache shard [64, k, 32768])). GPU time per draft round: eager 20 rounds enqueued /
20 (host ahead) and a 20-round CUDA graph for the new path; median of 5, max over ranks. Weights rotated over 2 lm_head
copies (> MALL); markov_w2 single copy (it is MALL-resident in serving too: read k times per round)."""
import os, statistics
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
import torch
import torch.distributed as dist
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import init_distributed_environment, initialize_model_parallel, get_tp_group

N, K, V, R = 32768, 8192, 262144, 256
rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
with set_current_vllm_config(VllmConfig()):
    init_distributed_environment(world, rank, "env://", rank, "nccl")
    initialize_model_parallel(tensor_model_parallel_size=world)
tp = get_tp_group()
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as vgemm
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from amd_kernels import warm_up
warm_up.set_auto(False)
from amd_kernels.gemm.bf16_n32768_k8192 import bf16_gemm_n32768_k8192, shuffle_weight
from amd_kernels.sampling.markov_gumbel_sharded_v262144_r256_ranks8 import make_comm, markov_gumbel_sharded

cpu_group = dist.new_group(backend="gloo")
comm = make_comm(rank, cpu_group, dev)
torch.manual_seed(1)
ws = [(torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16) for _ in range(2)]
wss = [shuffle_weight(w) for w in ws]
g0 = torch.Generator(device=dev).manual_seed(3)
w1 = (torch.randn(V, R, device=dev, generator=g0) * 0.05).to(torch.bfloat16)
w2 = (torch.randn(V, R, device=dev, generator=g0) * 0.05).to(torch.bfloat16)
w2s = w2[rank * N:(rank + 1) * N].contiguous()
MAXR = 64


def timeit(fn, iters=20, rounds=5):
    ts = []
    for _ in range(rounds):
        dist.barrier(group=cpu_group); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for i in range(iters):
            fn(i)
        b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / iters)
    t = torch.tensor([statistics.median(ts)], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def run(nseq, k):
    g = torch.Generator(device=dev).manual_seed(11)
    hs = [torch.randn(nseq * k, K, device=dev, generator=g).to(torch.bfloat16) for _ in range(2)]
    cache = torch.zeros(MAXR, k, V, dtype=torch.bfloat16, device=dev)
    cache_s = torch.zeros(MAXR, k, N, dtype=torch.bfloat16, device=dev)
    idx = torch.randperm(MAXR, device=dev, generator=g)[:nseq].to(torch.int32)
    temp = torch.ones(MAXR, device=dev)
    seeds = torch.randint(0, 2**40, (MAXR,), device=dev, generator=g)
    pos = torch.randint(1000, 300000, (nseq, k), device=dev, generator=g)
    cols = torch.arange(k, dtype=torch.int32, device=dev)
    anchor = torch.randint(0, V, (nseq,), device=dev, generator=g)
    base_l = torch.empty(nseq * k, N, dtype=torch.bfloat16, device=dev)
    out = torch.empty(nseq, k, dtype=torch.int64, device=dev)

    def base_round(i):
        base = tp.all_gather(vgemm(hs[i % 2], ws[i % 2]), -1).view(nseq, k, V)
        prev = anchor
        toks = []
        for j in range(k):
            bias = vgemm(w1[prev], w2)
            prev = gumbel_sample(base[:, j], idx, temp, seeds, pos[:, j] - 1, True, True, logits_cache=cache,
                                 logits_cache_col=cols[j], bias=bias)
            toks.append(prev)
        return toks

    def new_round(i):
        bf16_gemm_n32768_k8192(hs[i % 2], wss[i % 2], base_l, shuffled=True)
        markov_gumbel_sharded(comm, base_l, w1, w2s, anchor, idx, pos, temp, seeds, cache_s, out)

    for i in range(2):
        base_round(i); new_round(i)
    torch.cuda.synchronize()
    tb = timeit(base_round)
    tn = timeit(new_round)
    tm = timeit(lambda i: markov_gumbel_sharded(comm, base_l, w1, w2s, anchor, idx, pos, temp, seeds, cache_s, out))
    tm1 = timeit(lambda i: markov_gumbel_sharded(comm, base_l, w1, w2s, anchor, idx, pos, temp, seeds, cache_s, out,
                                                 persistent=False))
    # token agreement persistent vs per-step launches
    o1 = out.clone()
    markov_gumbel_sharded(comm, base_l, w1, w2s, anchor, idx, pos, temp, seeds, cache_s, out, persistent=False)
    torch.cuda.synchronize()
    agree = bool(torch.equal(o1, out))
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(20):
            new_round(i)
    torch.cuda.synchronize(); dist.barrier(group=cpu_group)
    tgr = timeit(lambda i: gr.replay(), iters=1) / 20
    if rank == 0:
        print(f"{nseq} {k} {nseq * k} | {tb:.1f} | {tn:.1f} | {tgr:.1f} | {tm:.1f} ({tm / k:.1f}/step) | "
              f"{tm1:.1f} | {agree}", flush=True)


if rank == 0:
    print("nseq k rows | vLLM draft round (gemm+AG+k steps) | new eager | new graph | new chain persistent | "
          "new chain k launches | same tokens", flush=True)
for nseq, k in [(1, 6), (2, 6), (4, 6), (8, 6), (8, 8), (16, 6), (16, 8), (32, 6), (32, 8)]:
    run(nseq, k)
    torch.cuda.empty_cache()
dist.barrier()
dist.destroy_process_group()
