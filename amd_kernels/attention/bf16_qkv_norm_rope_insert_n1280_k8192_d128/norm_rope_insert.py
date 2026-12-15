# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The prologue's tail on a bf16 qkv [M, 1280] (a GEMM's output), in place: per head the RMS norm (q, k), interleaved
RoPE (sliding layers) and the K / V insert, with ``kernel.py``'s epilogue arithmetic (bit for bit the fused kernel on
the same GEMM output). A wave owns two rows of one head (lane l: row l // 32, columns 4 (l % 32) .. + 3); a
workgroup of four waves owns eight (row, head) pairs, heads fastest.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from .kernel import HEADS, N, NQ, D, PRELOAD_HINTS, _e4m3x2, _f32_at, _gptr, _pack_bf16

NW = 4


@launcher
def compile_norm_rope_insert(sliding: bool, block_size: int):
    name = f"bf16_qkv_norm_rope_insert_tail_n{N}_d{D}_{'swa' if sliding else 'global'}_p{block_size}"

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(arg_qkv: fx.Int64, i32_m: fx.Int32, arg_pos: fx.Int64, arg_slot: fx.Int64, arg_cs: fx.Int64,
               arg_qw: fx.Int64, arg_kw: fx.Int64, arg_kc: fx.Int64, arg_vc: fx.Int64, arg_ks: fx.Int64,
               arg_vs: fx.Int64, i64_blk_b: fx.Int64, i32_tok_b: fx.Int32, i32_nsl: fx.Int32, f32_eps: fx.Float32,
               arg_dummy: fx.Int64):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        item = bid * NW + wave
        head = item % HEADS
        row = (item // HEADS) * 2 + lane // 32
        c4 = lane % 32
        live = row < i32_m
        rowc = live.select(row, fx.Int32(0))
        is_q = head < NQ
        is_v = head == NQ + 1
        is_kv = head >= NQ
        qr = buffer_ops.create_buffer_resource_from_addr(arg_qkv, num_records_bytes=i32_m * (N * 2))
        posr = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=i32_m * 8)
        slr = buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=i32_nsl * 8)
        wrs = buffer_ops.create_buffer_resource_from_addr(is_q.select(arg_qw, arg_kw), num_records_bytes=D * 4)
        raw = Vec(buffer_ops.buffer_load(qr, rowc * (N // 2) + head * (D // 2) + c4 * 2, vec_width=2,
                                         dtype=fx.Int32, mask=live))
        nwv = Vec(buffer_ops.buffer_load(wrs, c4 * 4, vec_width=4, dtype=fx.Float32))
        ins = live & is_kv & (row < i32_nsl)
        slot = fx.Int32(buffer_ops.buffer_load(slr, rowc * 2, vec_width=1, dtype=fx.Int32, mask=ins))
        if const_expr(sliding):
            pos = fx.Int32(buffer_ops.buffer_load(posr, rowc * 2, vec_width=1, dtype=fx.Int32))
            a = arg_cs + fx.Int64(pos) * (D * 4) + fx.Int64(c4 * 8)
            cs = (Vec(_llvm.load(T.vec(2, T.f32), _gptr(a), alignment=8)),
                  Vec(_llvm.load(T.vec(2, T.f32), _gptr(a + D * 2), alignment=8)))
        w0, w1 = fx.Int32(raw[0]), fx.Int32(raw[1])
        x = [(w0 << 16).bitcast(fx.Float32), (w0 & -65536).bitcast(fx.Float32),
             (w1 << 16).bitcast(fx.Float32), (w1 & -65536).bitcast(fx.Float32)]
        ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3])
        for sh in range_constexpr(5):
            ss = ss + ss.shuffle_xor(16 >> sh, 64)
        rstd = fx.Float32(_rocdl_ods.rsq(T.f32, fx.as_ir_value(ss * fx.Float32(1.0 / D) + f32_eps)))
        y = [(x[e] * rstd) * fx.Float32(nwv[e]) for e in range_constexpr(4)]
        if const_expr(sliding):
            z = []
            for p in range_constexpr(2):
                c = fx.Float32(cs[0][p])
                sn = fx.Float32(cs[1][p])
                z.append(y[2 * p] * c - y[2 * p + 1] * sn)
                z.append(y[2 * p + 1] * c + y[2 * p] * sn)
            y = z
        o = [is_v.select(x[e], y[e]) for e in range_constexpr(4)]
        pk = Vec.from_elements([_pack_bf16(o[0], o[1]), _pack_bf16(o[2], o[3])], fx.Int32)
        buffer_ops.buffer_store(pk, qr, rowc * (N // 2) + head * (D // 2) + c4 * 2, mask=live & (head != NQ + 1))
        ok = ins & (slot >= 0)
        sl = ok.select(slot, fx.Int32(0))
        base = is_v.select(arg_vc, arg_kc) + fx.Int64(sl // block_size) * i64_blk_b + \
            fx.Int64((sl % block_size) * i32_tok_b)
        if const_expr(sliding):
            a2 = ok.select(base + fx.Int64(c4 * 8), arg_dummy + fx.Int64(c4 * 8))
            _llvm.store(fx.as_ir_value(pk), _gptr(a2), alignment=8)
        else:
            sc = is_v.select(_f32_at(arg_vs), _f32_at(arg_ks))
            v0 = (fx.Int32(pk[0]) << 16).bitcast(fx.Float32) / sc
            v1 = (fx.Int32(pk[0]) & -65536).bitcast(fx.Float32) / sc
            v2 = (fx.Int32(pk[1]) << 16).bitcast(fx.Float32) / sc
            v3 = (fx.Int32(pk[1]) & -65536).bitcast(fx.Float32) / sc
            word = (_e4m3x2(v0, v1) & 0xFFFF) | (_e4m3x2(v2, v3) << 16)
            a2 = ok.select(base + fx.Int64(c4 * 4), arg_dummy + fx.Int64(c4 * 4))
            _llvm.store(fx.as_ir_value(word), _gptr(a2), alignment=4)

    @flyc.jit
    def launch(arg_qkv: fx.Int64, i32_m: fx.Int32, arg_pos: fx.Int64, arg_slot: fx.Int64, arg_cs: fx.Int64,
               arg_qw: fx.Int64, arg_kw: fx.Int64, arg_kc: fx.Int64, arg_vc: fx.Int64, arg_ks: fx.Int64,
               arg_vs: fx.Int64, i64_blk_b: fx.Int64, i32_tok_b: fx.Int32, i32_nsl: fx.Int32, f32_eps: fx.Float32,
               arg_dummy: fx.Int64, stream: fx.Stream):
        items = ((i32_m + 1) // 2) * HEADS
        kernel(arg_qkv, i32_m, arg_pos, arg_slot, arg_cs, arg_qw, arg_kw, arg_kc, arg_vc, arg_ks, arg_vs, i64_blk_b,
               i32_tok_b, i32_nsl, f32_eps, arg_dummy).launch(
            grid=((items + NW - 1) // NW, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
