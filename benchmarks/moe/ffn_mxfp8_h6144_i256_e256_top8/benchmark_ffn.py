# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of the FFN half of a decode layer on 8 ranks: one launch against the separate launches vLLM runs.

  separate   the custom all-reduce with residual add and RMSNorm, GateLinear's fp32 GEMM, ``biased_grouped_topk``
             (vLLM's own top-k kernel at one row under graph capture), vLLM's ``AiterMxfp8Experts`` (expert sort, MXFP8
             quant, gate / up, MXFP8 quant, down, copy), the all-reduce with residual add and RMSNorm. It has no shared
             expert, which vLLM runs beside the routed ones on another stream: a lower bound.
  ffn        this launch, shared expert included; it returns the stream
  ffn+norm   the launch and an RMSNorm of its output: the outputs of ``separate``

One graph an arm of 24 calls on 24 inputs over 2 weight copies (1.2 GB of experts each); the arms alternate and the ranks
meet before each timing. us a call: the slowest rank's median.
``--same-experts``: the rows of a call are equal, so they all pick the same eight experts.
Run: python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py [--same-experts] [rows ...]
"""
import os
import statistics
import sys
import types

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
CALLS, WORLD, EPS, SCALE, ROUNDS, REPS, H = 24, 8, 1e-5, 2.5, 17, 3, 6144


def experts(w13, w13s, w2, w2s):
    """vLLM's routed experts over one weight copy: ``run(out, x, ids, weights)``."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import AiterMxfp8Experts

    ex = AiterMxfp8Experts.__new__(AiterMxfp8Experts)
    ex.quant_config = types.SimpleNamespace(gemm1_clamp_limit=None)
    ex.w1_scale_val, ex.w2_scale_val = w13s, w2s

    def run(out, x, ids, weights):
        ex.apply(output=out, hidden_states=x, w1=w13, w2=w2, topk_weights=weights, topk_ids=ids,
                 activation=MoEActivation.SILU, global_num_experts=256, expert_map=None, a1q_scale=None, a2_scale=None,
                 workspace13=None, workspace2=None, expert_tokens_meta=None, apply_router_weight_on_input=False)

    return run


def worker(rank, port, rows, same):
    torch.cuda.set_device(rank)
    torch.set_num_threads(8)
    import aiter  # noqa: F401  (before vllm, as in serving)
    from aiter import rms_norm
    from aiter.dist.parallel_state import (ensure_model_parallel_initialized, get_tp_group, graph_capture,
                                           init_distributed_environment, set_custom_all_reduce)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router.gate_linear import fp32_router_gemm_dispatch_impl

    from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import FfnState, FfnWeights, ffn, shuffle_shared
    from tests.moe.ffn_mxfp8_h6144_i256_e256_top8.test_ffn_ranks8 import inputs, load

    set_custom_all_reduce(True)
    init_distributed_environment(world_size=WORLD, rank=rank, distributed_init_method=f"tcp://127.0.0.1:{port}")
    ensure_model_parallel_initialized(WORLD, 1)
    comm, group = get_tp_group().device_communicator.ca_comm, get_tp_group().cpu_group
    assert comm is not None and not comm.disabled
    dev = torch.device("cuda", rank)
    raw, sraw, w = load(rank, dev)
    w13, w2, w13s, w2s = (t.contiguous() for t in rocm_aiter_ops.shuffle_mxfp8_moe_weights(
        raw[0].view(torch.float8_e4m3fn), raw[2].view(torch.float8_e4m3fn), raw[1], raw[3]))
    norm, bias, shared = w.post_norm, w.bias, shuffle_shared(*sraw)
    copies = [tuple(t.clone() for t in (w.w_gate, w13, w13s, w2, w2s)) for _ in range(2)]
    for c in copies:
        c[1].is_shuffled = c[3].is_shuffled = True
    del raw, w13, w13s, w2, w2s, w
    gates, moe = [c[0].float() for c in copies], [experts(*c[1:]) for c in copies]
    ours = [FfnWeights(c[0], bias, *c[1:], shared, norm) for c in copies]
    state = FfnState(dev, rank, tp=WORLD, group=group)
    say = print if rank == 0 else lambda *a, **k: None
    say(f"{'rows':>4} {'separate':>9} {'ffn':>7} {'speedup':>8} {'ffn+norm':>9} {'speedup':>8}")

    for m in rows:
        io = [inputs(rank, dev, m, i) for i in range(CALLS)]
        if same:
            io = [tuple(t[:1].expand(m, H).contiguous() for t in pair) for pair in io]
        partial, outs = ([torch.empty_like(r) for _, r in io] for _ in range(2))

        def separate(i):
            x, h = comm.custom_fused_ar_rms(*io[i], norm, EPS, True)
            logits = fp32_router_gemm_dispatch_impl(x, gates[i % 2], False)
            tw, ti = torch.empty(m, 8, device=dev), torch.empty(m, 8, dtype=torch.int32, device=dev)
            rocm_aiter_ops.biased_grouped_topk(logits, bias, tw, ti, 1, 1, True, SCALE)
            moe[i % 2](partial[i], x, ti, tw)
            return comm.custom_fused_ar_rms(partial[i], h, norm, EPS, True)

        def one(i):
            if i == 0:
                state.step_begin()
            return ffn(state, ours[i % 2], *io[i], slot=i, out=outs[i])

        arms = (separate, one, lambda i: rms_norm(one(i), norm, EPS))
        for f in arms:
            for i in range(CALLS):
                f(i)
        torch.cuda.synchronize()
        dist.barrier(group)
        graphs, keep, times = [], [], [[] for _ in arms]
        with graph_capture() as capture:
            for f in arms:
                graphs.append(torch.cuda.CUDAGraph())
                with torch.cuda.graph(graphs[-1], stream=capture.stream):
                    keep.append([f(i) for i in range(CALLS)])
        for r in range(ROUNDS):
            for k in range(len(arms)) if r % 2 == 0 else reversed(range(len(arms))):
                torch.cuda.synchronize()
                dist.barrier(group)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(REPS):
                    graphs[k].replay()
                b.record()
                torch.cuda.synchronize()
                times[k].append(a.elapsed_time(b) * 1000 / (REPS * CALLS))
        assert not state.failed(), state.failures()[:4]
        us = torch.tensor([statistics.median(t[2:]) for t in times], dtype=torch.float64)
        dist.all_reduce(us, op=dist.ReduceOp.MAX, group=group)
        base, this, normed = us.tolist()
        say(f"{m:4d} {base:9.2f} {this:7.2f} {base / this:7.2f}x {normed:9.2f} {base / normed:7.2f}x", flush=True)
        del graphs, keep
        torch.cuda.empty_cache()
    dist.barrier(group)
    state.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    args = [v for v in sys.argv[1:] if v != "--same-experts"]
    mp.spawn(worker, args=(int(os.environ.get("MASTER_PORT", "29681")), [int(v) for v in args] or
                           [1, 2, 4, 8, 12, 16], "--same-experts" in sys.argv), nprocs=WORLD)
