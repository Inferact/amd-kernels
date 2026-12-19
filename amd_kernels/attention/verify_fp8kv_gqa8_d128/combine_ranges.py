# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Combine of ``kernel.py``'s partials: a workgroup per (request, tile, ``dg`` d-tiles) merges the request's partial
slots in fp32 (log2-sum-exp weights), applies the V scale and writes the bf16 output rows. Its 4 waves take every
4th slot (each lane keeps up to 16 slot loads in flight) and merge through LDS in wave order, so the result does not
depend on timing."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import MAX_REQS
from .kernel import _request_group
from .kernel_ranges import D, HG, NC, NDT, _as_f32, _exp2, _maxf_nn, _pk_bf16, _work_map, part_floats, tiles

CW = 4  # waves per workgroup
LOADS = 16  # 16-byte slot loads in flight per lane


def compile_combine(ql: int, dg: int, grouped: bool = False):
    """``dg``: d-tiles per workgroup (1, 2, 4 or 8)."""
    assert NDT % dg == 0
    QL, DG = ql, dg
    NT = tiles(QL)
    PF = part_floats(QL)
    LSE0 = NT * NDT * 64 * 4
    U = max(1, LOADS // DG)
    NDG = NDT // DG
    name = f"verify_fp8kv_combine_gqa8_d128_q{QL}_g{DG}"
    if grouped:
        name += "_grouped"

    @fx.struct
    class Shared:
        acc: fx.Array[fx.Float32, CW * (2 + 4 * DG) * 64, 16]

    @flyc.kernel(name=name, known_block_size=[64 * CW, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        arg_seq: fx.Int64,
        arg_vs: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_out: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        sh = smem.acc.ptr
        lane = fx.thread_idx.x % 64
        wv = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.thread_idx.x // 64))
        if const_expr(grouped):
            first, i32_reqs, arg_seq, arg_part = _request_group(i32_reqs, arg_seq, arg_part, i64_part_bytes)
            arg_out = arg_out + fx.Int64(first) * QL * fx.Int64(i32_H) * (D * 2)
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        req = bx // (NT * NDG)
        j = (bx // NDG) % NT
        dt0 = (bx % NDG) * DG
        n, g = lane % 16, lane // 16
        f32p = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
        v_scale = fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_vs))[0])
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        s_lane, nch_lane, cum_lane, total = _work_map(arg_seq, i32_reqs, lane, QL)
        nch = fx.Int32(fx.rocdl.readlane(T.i32, nch_lane, req))
        cum = fx.Int32(fx.rocdl.readlane(T.i32, cum_lane, req))
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
        if nch > 0:
            w0 = ((cum + 1) * i32_g - 1) // total
            w1 = ((cum + nch) * i32_g - 1) // total
            cnt = w1 - w0 + 1
            steps = (cnt + (CW * U - 1)) // (CW * U)
            init = [neg_inf, fx.Float32(0.0)] + [zero4 for _ in range_constexpr(DG)]
            res = init
            for it, st in range(fx.Index(0), fx.Index(steps), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
                m = fx.Float32(st[0])
                lsum = fx.Float32(st[1])
                acc = [Vec(st[2 + d]) for d in range_constexpr(DG)]
                ws = [w0 + (fx.Int32(it) * U + u) * CW + wv for u in range_constexpr(U)]
                oks = [ww <= w1 for ww in ws]
                slots = [((oks[u].select(ws[u], w0) + req) * i32_hkv + kvh) * PF for u in range_constexpr(U)]
                lses = [
                    _as_f32(buffer_ops.buffer_load(pr, sl + LSE0 + j * NC + n, vec_width=1, dtype=fx.Int32))
                    for sl in slots
                ]
                os_ = [
                    [
                        Vec(
                            buffer_ops.buffer_load(
                                pr, sl + ((j * NDT + dt0 + d) * 64 + lane) * 4, vec_width=4, dtype=fx.Int32
                            )
                        ).bitcast(fx.Float32)
                        for d in range_constexpr(DG)
                    ]
                    for sl in slots
                ]
                lses = [ok.select(x, neg_inf) for ok, x in zip(oks, lses)]
                mn = m
                for x in lses:
                    mn = _maxf_nn(mn, x)
                mu = (mn == neg_inf).select(fx.Float32(0.0), mn)
                al = _exp2(m - mu)
                acc = [a * Vec.filled(4, al, fx.Float32) for a in acc]
                lsum = lsum * al
                for u in range_constexpr(U):
                    live_u = lses[u] > neg_inf
                    wgt = live_u.select(_exp2(lses[u] - mu), fx.Float32(0.0))
                    for d in range_constexpr(DG):
                        o_u = Vec.from_elements([live_u.select(os_[u][d][e], fx.Float32(0.0)) for e in range_constexpr(4)], fx.Float32)
                        acc[d] = acc[d] + o_u * Vec.filled(4, wgt, fx.Float32)
                    lsum = lsum + wgt
                res = yield [fx.as_ir_value(mn), fx.as_ir_value(lsum)] + [fx.as_ir_value(a) for a in acc]
            # waves -> LDS; wave 0 merges in wave order
            stride = 2 + 4 * DG
            base = (wv * stride) * 64 + lane
            sh[base] = fx.Float32(res[0])
            sh[base + 64] = fx.Float32(res[1])
            for d in range_constexpr(DG):
                a = Vec(res[2 + d])
                for e in range_constexpr(4):
                    sh[base + (2 + 4 * d + e) * 64] = a[e]
            fx.gpu.barrier()
            if wv == 0:
                ms = [fx.Float32(sh[(ww * stride) * 64 + lane]) for ww in range_constexpr(CW)]
                big = ms[0]
                for ww in range_constexpr(1, CW):
                    big = _maxf_nn(big, ms[ww])
                big = (big == neg_inf).select(fx.Float32(0.0), big)
                wts = [_exp2(ms[ww] - big) for ww in range_constexpr(CW)]
                lt = fx.Float32(0.0)
                for ww in range_constexpr(CW):
                    lt = lt + fx.Float32(sh[(ww * stride + 1) * 64 + lane]) * wts[ww]
                inv = (lt > fx.Float32(0.0)).select(v_scale / lt, fx.Float32(0.0))
                t = 2 * j + n // 8
                outr = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=fx.Int64(i32_reqs * QL) * fx.Int64(i32_H) * (D * 2)
                )
                row = ((req * QL + t) * i32_H + kvh * HG + n % 8) * D
                for d in range_constexpr(DG):
                    o = []
                    for e in range_constexpr(4):
                        x = fx.Float32(0.0)
                        for ww in range_constexpr(CW):
                            x = x + fx.Float32(sh[(ww * stride + 2 + 4 * d + e) * 64 + lane]) * wts[ww]
                        o.append(x * inv)
                    o2 = Vec.from_elements([_pk_bf16(o[0], o[1]), _pk_bf16(o[2], o[3])], fx.Int32)
                    buffer_ops.buffer_store(o2, outr, (row + 16 * (dt0 + d) + 4 * g) // 2, mask=t < QL)

    @flyc.jit
    def launch(
        arg_seq: fx.Int64,
        arg_vs: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
        arg_out: fx.Int64,
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        stream: fx.Stream,
    ):
        groups = (i32_reqs + MAX_REQS - 1) // MAX_REQS if const_expr(grouped) else 1
        # A shorter slice's extra lane has zero chunks in _work_map.
        width = (i32_reqs + groups - 1) // groups if const_expr(grouped) else i32_reqs
        kernel(i32_reqs, i32_g, i32_H, i32_hkv, arg_seq, arg_vs, arg_part, i64_part_bytes, arg_out).launch(
            grid=(width * (NT * NDG), i32_hkv, groups), block=(64 * CW, 1, 1), stream=stream
        )

    launch.kernel_name = name
    return launch
