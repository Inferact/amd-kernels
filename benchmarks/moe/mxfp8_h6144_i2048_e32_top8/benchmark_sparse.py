# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph-replay benchmark of the sparse local-slot routed path on an EP8 local-id slot pattern
(~1/8 valid slots per global top-8 token): fixed 8-slot routing (dummy slots to local 0, weight 0)
with reduce, the sparse mapped/out entry with reduce (the vLLM bridge path: global ids + expert_map,
BF16 output written in place), and AITER's MXFP8 MoE with global ids + expert mask."""

import argparse
import json

import torch

import torch.nn.functional as F

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import mxfp8_moe_local, mxfp8_moe_routed
from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8.reduce import reduce_slots
from benchmark_moe import H, I, E, TOPK, _aiter_mxfp8_weights, _mxfp8_weights, _make_act, measure


def _ep8_routing(m):
    g = torch.Generator(device="cuda").manual_seed(9000 + m)
    gids = torch.rand((m, 256), device="cuda", generator=g).topk(TOPK).indices.int().contiguous()
    gwt = torch.rand((m, TOPK), device="cuda", generator=g) + 0.5
    gwt = (gwt / gwt.sum(1, keepdim=True) * 2.5).float().contiguous()
    valid = gids < E
    lid = torch.where(valid, gids, -1).int().contiguous()
    fid = torch.where(valid, gids, 0).int().contiguous()
    fwt = torch.where(valid, gwt, torch.zeros_like(gwt)).contiguous()
    return gids, gwt, lid, fid, fwt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, nargs="+",
                   default=[1, 8, 16, 32, 64, 128, 256, 512, 640, 641, 1024, 2048, 4096, 8192])
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--replays", type=int, default=10)
    p.add_argument("--skip-aiter", action="store_true")
    args = p.parse_args()
    props = torch.cuda.get_device_properties(0)
    print(json.dumps({"gpu": props.name, "torch": torch.__version__, "shape": [H, I, E, TOPK],
                      "pattern": "ep8_local_1/8"}), flush=True)
    raw8, w8 = _mxfp8_weights()
    aw = None if args.skip_aiter else _aiter_mxfp8_weights(raw8)
    if aw is not None:
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        mask = torch.zeros(256, device="cuda", dtype=torch.int32)
        mask[:E] = 1
    for m in args.tokens:
        copies = 100 if m <= 2048 else 16
        xs = [_make_act(m, i) for i in range(copies)]
        gids, gwt, lid, fid, fwt = _ep8_routing(m)
        # correctness: mapped bridge path == local sparse == fixed bitwise
        emap = torch.full((256,), -1, dtype=torch.int32, device="cuda")
        emap[:E] = torch.arange(E, dtype=torch.int32, device="cuda")
        out = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
        y_sp = mxfp8_moe_local(xs[0], w8, topk_weights=gwt, topk_ids=gids, expert_map=emap, out=out)
        y_local = mxfp8_moe_local(xs[0], w8, topk_weights=gwt, topk_ids=lid)
        y_fx = reduce_slots(mxfp8_moe_routed(xs[0], w8, topk_weights=fwt, topk_ids=fid))
        y_ref = y_sp.clone()  # timing below reuses out; keep the xs[0] result for AITER cos
        row = {"tokens": m, "copies": copies,
               "sparse_eq_fixed": bool(torch.equal(y_sp, y_fx)),
               "map_eq_local": bool(torch.equal(y_sp, y_local))}
        row["ep8_fixed_routed_reduce"] = measure(
            lambda x: reduce_slots(mxfp8_moe_routed(x, w8, topk_weights=fwt, topk_ids=fid)), xs, args)
        row["ep8_sparse_routed_reduce"] = measure(
            lambda x: mxfp8_moe_local(x, w8, topk_weights=gwt, topk_ids=gids,
                                      expert_map=emap, out=out), xs, args)
        if aw is not None:
            def aiter_call(x):
                return fused_moe(x, aw[0], aw[1], gwt, gids, mask, ActivationType.Silu,
                                 QuantType.per_1x32, False, aw[2], aw[3], None, None,
                                 gate_mode="interleave", dtype=torch.bfloat16, swiglu_limit=0.0)
            ya = aiter_call(xs[0]).float()
            nz = y_ref.float().norm(dim=-1) > 1e-6
            if nz.any():
                row["aiter_cos_nz_min"] = round(
                    F.cosine_similarity(ya, y_ref.float(), dim=-1)[nz].min().item(), 5)
            row["ep8_aiter"] = measure(aiter_call, xs, args)
        print(json.dumps(row), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
