# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Combine of ``kernel.py``'s partials: a workgroup per (request, query position, ``heads`` heads) merges the request's
partial slots in fp32 (fp16 O widened, log2-sum-exp weights), applies the V scale and writes the bf16 output rows.
Thread (head, group s, quad q) loads head dims 4 q .. 4 q + 3 of every ``8 / heads``-th slot from s, ``loads`` slots at
a time; a head's groups merge through LDS in group order, so the result does not depend on timing."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops

from . import MAX_REQS
from .kernel import (
    HG, PRELOAD_HINTS, D, _as_f32, _exp2, _global_i32_ptr, _maxf_nn, _pk_bf16, _request_group, part_floats,
)

THREADS = 256


def compile_combine(ql: int, heads: int, loads: int, grouped: bool = False):
    """``heads``: query heads per workgroup (1, 2, 4 or 8); ``loads``: slot loads in flight per thread."""
    assert HG % heads == 0
    QL, HW, U = ql, heads, loads
    GR = THREADS // (32 * HW)  # slot groups per head
    PF = part_floats(QL)
    LSE0 = QL * HG * D // 2
    name = f"verify_fp8kv_combine_gqa8_d128_q{QL}_h{HW}_u{U}"
    if grouped:
        name += "_grouped"

    @fx.struct
    class Shared:
        acc: fx.Array[fx.Float32, THREADS * 6, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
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
        tx = fx.thread_idx.x
        hl = tx // (32 * GR)
        sg = (tx // 32) % GR
        dq = tx % 32
        bx = fx.block_idx.x
        kvh = fx.block_idx.y
        req = bx // (QL * (HG // HW))
        t = (bx // (HG // HW)) % QL
        row = t * HG + (bx % (HG // HW)) * HW + hl
        # a vector load, issued first: its wait at the merge then finds it landed
        vsr = buffer_ops.create_buffer_resource_from_addr(arg_vs, num_records_bytes=4)
        v_scale = _as_f32(buffer_ops.buffer_load(vsr, 0, vec_width=1, dtype=fx.Int32))
        if const_expr(grouped):
            first, i32_reqs, arg_seq, arg_part = _request_group(i32_reqs, arg_seq, arg_part, i64_part_bytes)
            arg_out = arg_out + fx.Int64(first) * QL * fx.Int64(i32_H) * (D * 2)
            valid = req < i32_reqs
            seq = fx.Int32(_global_i32_ptr(arg_seq)[valid.select(req, fx.Int32(0))])
            seq = valid.select(seq, fx.Int32(0))
        else:
            seq = fx.Int32(_global_i32_ptr(arg_seq)[req])
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
        meta = i32_g * i32_hkv * PF + req * 2
        st = fx.Int32(buffer_ops.buffer_load(pr, meta, vec_width=1, dtype=fx.Int32))
        cnt = fx.Int32(buffer_ops.buffer_load(pr, meta + 1, vec_width=1, dtype=fx.Int32))
        st = fx.Int32(fx.rocdl.readfirstlane(T.i32, st))
        cnt = fx.Int32(fx.rocdl.readfirstlane(T.i32, cnt))
        if seq >= QL:
            init = [neg_inf, fx.Float32(0.0), zero4]
            steps = (cnt + (GR * U - 1)) // (GR * U)
            res = init
            for it, stt in range(fx.Index(0), fx.Index(steps), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
                m = fx.Float32(stt[0])
                lsum = fx.Float32(stt[1])
                acc = Vec(stt[2])
                base = fx.Int32(it) * (GR * U) + sg
                oks = [base + GR * i < cnt for i in range_constexpr(U)]
                slots = [((st + oks[i].select(base + GR * i, fx.Int32(0))) * i32_hkv + kvh) * PF
                         for i in range_constexpr(U)]
                lses = [
                    _as_f32(buffer_ops.buffer_load(pr, sl + LSE0 + row, vec_width=1, dtype=fx.Int32)) for sl in slots
                ]
                os_ = [Vec(buffer_ops.buffer_load(pr, sl + (row * D + 4 * dq) // 2, vec_width=2, dtype=fx.Int32))
                       .bitcast(fx.Float16).to(fx.Float32) for sl in slots]
                lses = [ok.select(x, neg_inf) for ok, x in zip(oks, lses)]
                mn = m
                for x in lses:
                    mn = _maxf_nn(mn, x)
                mu = (mn == neg_inf).select(fx.Float32(0.0), mn)
                al = _exp2(m - mu)
                acc = acc * Vec.filled(4, al, fx.Float32)
                lsum = lsum * al
                for i in range_constexpr(U):
                    live = lses[i] > neg_inf
                    wgt = live.select(_exp2(lses[i] - mu), fx.Float32(0.0))
                    o_i = Vec.from_elements([live.select(os_[i][e], fx.Float32(0.0)) for e in range_constexpr(4)],
                                            fx.Float32)
                    acc = acc + o_i * Vec.filled(4, wgt, fx.Float32)
                    lsum = lsum + wgt
                res = yield [fx.as_ir_value(mn), fx.as_ir_value(lsum), fx.as_ir_value(acc)]
            hbase = hl * GR * 6 * 32
            base = hbase + (sg * 6) * 32 + dq
            sh[base] = fx.Float32(res[0])
            sh[base + 32] = fx.Float32(res[1])
            a = Vec(res[2])
            for e in range_constexpr(4):
                sh[base + (2 + e) * 32] = a[e]
            fx.gpu.barrier()
            if sg == 0:
                ms = [fx.Float32(sh[hbase + (gg * 6) * 32 + dq]) for gg in range_constexpr(GR)]
                big = ms[0]
                for gg in range_constexpr(1, GR):
                    big = _maxf_nn(big, ms[gg])
                big = (big == neg_inf).select(fx.Float32(0.0), big)
                wts = [_exp2(ms[gg] - big) for gg in range_constexpr(GR)]
                lt = fx.Float32(0.0)
                for gg in range_constexpr(GR):
                    lt = lt + fx.Float32(sh[hbase + (gg * 6 + 1) * 32 + dq]) * wts[gg]
                inv = (lt > fx.Float32(0.0)).select(v_scale / lt, fx.Float32(0.0))
                o = []
                for e in range_constexpr(4):
                    x = fx.Float32(0.0)
                    for gg in range_constexpr(GR):
                        x = x + fx.Float32(sh[hbase + (gg * 6 + 2 + e) * 32 + dq]) * wts[gg]
                    o.append(x * inv)
                outr = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=fx.Int64(i32_reqs * QL) * fx.Int64(i32_H) * (D * 2)
                )
                orow = ((req * QL + t) * i32_H + kvh * HG + row % HG) * D
                o2 = Vec.from_elements([_pk_bf16(o[0], o[1]), _pk_bf16(o[2], o[3])], fx.Int32)
                buffer_ops.buffer_store(o2, outr, (orow + 4 * dq) // 2)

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
        width = (i32_reqs + groups - 1) // groups if const_expr(grouped) else i32_reqs
        kernel(i32_reqs, i32_g, i32_H, i32_hkv, arg_seq, arg_vs, arg_part, i64_part_bytes, arg_out).launch(
            grid=(width * (QL * (HG // HW)), i32_hkv, groups), block=(THREADS, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = dict(PRELOAD_HINTS)
    return launch
