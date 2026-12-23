# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay benchmark of the H6144 I2048 E32 top8 MXFP8 routed MoE against the A4W4
package and AITER's MXFP8 MoE. Run in the vLLM ROCm nightly image (AITER/vLLM)."""

import argparse
import json
import statistics

import torch

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import MoeWeights, mxfp8_moe_routed
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reference import mxfp8_quant_ref
from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8 import (MoeWeights as Mxfp4Weights,
                                                        mxfp4_moe_routed)
from amd_kernels.moe.mxfp4_h6144_i2048_e32_top8.reference import mxfp4_quant_ref  # noqa: F401

H, I, E, TOPK = 6144, 2048, 32, 8


def _mxfp8_weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    w13f = torch.randn((E, 2 * I, H), device="cuda", generator=g) * 0.05
    w2f = torch.randn((E, H, I), device="cuda", generator=g) * 0.05
    w13q, w13s = mxfp8_quant_ref(w13f)
    w2q, w2s = mxfp8_quant_ref(w2f)
    gate = (torch.randn((E, H), device="cuda", generator=g) * H**-0.5).float()
    bias = (torch.randn((E,), device="cuda", generator=g) * 0.01).float()
    raw = (w13q, w13s, w2q, w2s)
    w = MoeWeights.from_row_major(gate, bias, *raw)
    return raw, w


def _mxfp4_weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    def rnd(lo, hi, shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g)
    raw = (rnd(0, 256, (E, 2 * I, H // 2)), rnd(118, 124, (E, 2 * I, H // 32)),
           rnd(0, 256, (E, H, I // 2)), rnd(118, 124, (E, H, I // 32)))
    gate = (torch.randn((E, H), device="cuda", generator=g) * H**-0.5).float()
    bias = (torch.randn((E,), device="cuda", generator=g) * 0.01).float()
    return raw, Mxfp4Weights.from_row_major(gate, bias, *raw)


def _aiter_mxfp8_weights(raw):
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight
    w13q, w13s, w2q, w2s = raw
    w13 = shuffle_weight(w13q.view(torch.float8_e4m3fn), is_guinterleave=True, gate_up=True)
    w2 = shuffle_weight(w2q.view(torch.float8_e4m3fn), is_guinterleave=True, gate_up=False)
    s13 = shuffle_scale(w13s.reshape(-1, H // 32), E, is_guinterleave=True, gate_up=True)
    s2 = shuffle_scale(w2s.reshape(-1, I // 32))
    return w13, w2, s13, s2


def _make_routing(m):
    g = torch.Generator(device="cuda").manual_seed(m)
    ids = torch.rand((m, E), device="cuda", generator=g).topk(TOPK).indices.int().contiguous()
    wt = torch.rand((m, TOPK), device="cuda", generator=g) + 0.5
    wt = (wt / wt.sum(1, keepdim=True) * 2.5).float().contiguous()
    return wt, ids


def _make_act(m, i):
    g = torch.Generator(device="cuda").manual_seed(1000 * m + i)
    return (torch.randn((m, H), device="cuda", generator=g) * 0.5).bfloat16()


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
    return {"median_us": round(statistics.median(samples), 1), "range_us": [round(min(samples), 1), round(max(samples), 1)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128, 256, 512, 640, 641, 1024, 2048, 4096, 8192])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--skip-aiter", action="store_true")
    p.add_argument("--skip-a4w4", action="store_true")
    args = p.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(json.dumps({"gpu": props.name, "torch": torch.__version__, "shape": [H, I, E, TOPK]}), flush=True)
    raw8, w8 = _mxfp8_weights()
    raw4, w4 = (None, None) if args.skip_a4w4 else _mxfp4_weights()
    aw = None if args.skip_aiter else _aiter_mxfp8_weights(raw8)
    if aw is not None:
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        def aiter_call(x, wt, ids):
            # Non-EP local routing: expert_mask must be None (passing a local-id-shaped mask
            # selects AITER's EP path, which expects global ids and returns wrong output).
            return fused_moe(x, aw[0], aw[1], wt, ids, None, ActivationType.Silu,
                             QuantType.per_1x32, False, aw[2], aw[3], None, None,
                             gate_mode="interleave", dtype=torch.bfloat16, swiglu_limit=0.0)
    for m in args.tokens:
        copies = 100 if m <= 2048 else 16
        xs = [_make_act(m, i) for i in range(copies)]
        wt, ids = _make_routing(m)
        row = {"tokens": m, "copies": copies}
        row["w8a8_routed"] = measure(lambda x: mxfp8_moe_routed(x, w8, topk_weights=wt, topk_ids=ids), xs, args)
        if raw4 is not None:
            row["a4w4_routed"] = measure(lambda x: mxfp4_moe_routed(x, w4, topk_weights=wt, topk_ids=ids), xs, args)
        if aw is not None:
            try:
                row["aiter_mxfp8"] = measure(lambda x: aiter_call(x, wt, ids), xs, args)
            except Exception as e:
                row["aiter_mxfp8"] = {"error": str(e).splitlines()[0][:200]}
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
