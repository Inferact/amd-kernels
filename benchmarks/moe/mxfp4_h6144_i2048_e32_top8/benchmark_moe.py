# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay benchmark of the H6144 I2048 E32 top8 entry against the current AITER routed
path and with the shared expert alone. Run in the vLLM ROCm nightly image (AITER/vLLM)."""

import argparse
import json
import statistics

import torch

from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8 import (MoeWeights, SharedWeights, mxfp4_moe, mxfp4_moe_routed,
                                                         shared_expert_forward)
from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8.reference import mxfp4_quant_ref  # noqa: F401  (benchmark warmup)
from tests.moe.mxfp4_h6144_i2048_e32_top8.workload import (H, I, E, TOPK, make_activation, make_experts,
                                                           make_routing, make_shared)


def _weights():
    raw = make_experts(seed=0)
    w13, s13, w2, s2 = raw
    sraw, shared = make_shared()
    g = torch.Generator(device="cuda").manual_seed(100)
    gate = (torch.randn((E, H), device="cuda", generator=g) / H**0.5).float()
    bias = (torch.randn((E,), device="cuda", generator=g) * 0.01).float()
    w = MoeWeights.from_row_major(gate, bias, *raw, shared=shared, routed_scaling_factor=2.5)
    return raw, sraw, w, shared


def _aiter_weights(raw):
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    w13, s13, w2, s2 = raw
    fp4 = torch.float4_e2m1fn_x2
    w13_sh = shuffle_weight(w13.view(fp4), layout=(16, 16))
    w2_sh = shuffle_weight(w2.view(fp4), layout=(16, 16))
    s13_sh = e8m0_shuffle(s13.reshape(E * 2 * I, -1)).view(torch.uint8).view(E, 2 * I, -1)
    s2_sh = e8m0_shuffle(s2.reshape(E * H, -1)).view(torch.uint8).view(E, H, -1)
    return w13_sh, w2_sh, s13_sh, s2_sh


def _aiter_call(aw, x, wt, ids, qdtype):
    from vllm._aiter_ops import rocm_aiter_ops

    w13_sh, w2_sh, s13_sh, s2_sh = aw
    return rocm_aiter_ops.fused_moe(
        x, w13_sh, w2_sh, wt, ids, quant_method=3,
        activation_method=rocm_aiter_ops.get_aiter_activation_type("silu"),
        w1_scale=s13_sh, w2_scale=s2_sh, output_dtype=torch.bfloat16, gate_mode="separated",
        swiglu_limit=0.0, q_dtype_a=qdtype)


def measure(fn, xs, args):
    fn(xs[0])
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for x in xs:
            fn(x)
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(args.replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (args.replays * len(xs)))
    return {"median_us": statistics.median(samples), "range_us": [min(samples), max(samples)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128, 256, 512, 640, 641, 1024, 2048, 4096, 8192])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--skip-aiter", action="store_true")
    args = parser.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(json.dumps({"gpu": props.name, "torch": torch.__version__, "shape": [H, I, E, TOPK]}), flush=True)
    raw, sraw, w, shared = _weights()
    aw = None if args.skip_aiter else _aiter_weights(raw)
    fp4 = torch.float4_e2m1fn_x2
    fp8 = torch.float8_e4m3fn
    for m in args.tokens:
        copies = 100 if m <= 2048 else 16
        xs = [make_activation(m, seed=1000 * m + i) for i in range(copies)]
        wt, ids = make_routing(m, seed=m)
        row = {"tokens": m, "copies": copies}
        row["routed_a4w4"] = measure(lambda x: mxfp4_moe_routed(x, w, topk_weights=wt, topk_ids=ids), xs, args)
        row["full_block"] = measure(lambda x: mxfp4_moe(x, w), xs, args)
        row["shared"] = measure(lambda x: shared_expert_forward(x, shared), xs, args)
        if aw is not None:
            for name, qd in (("aiter_a4w4", fp4), ("aiter_a8w4", fp8), ("aiter_default", None)):
                try:
                    row[name] = measure(lambda x, qd=qd: _aiter_call(aw, x, wt, ids, qd), xs, args)
                except Exception as e:
                    row[name] = {"error": str(e).splitlines()[0][:200]}
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
