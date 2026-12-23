# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Portions adapted from AITER (https://github.com/ROCm/aiter), aiter/ops/flydsl/kernels/mqa_logits/fp8_mqa_logits.py and
# fp8_paged_mqa_logits_gfx950.py.
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FP8 MQA logits for ragged prefill rows over staged contiguous FP8 keys (gfx950, FlyDSL).

The per-page ragged-row schedule and MFMA tile mapping came from AITER's FlyDSL FP8 MQA-logits kernels.

A workgroup owns ``rows_per_cta`` consecutive query rows and a slice of their shared key window. Each wave walks its
slice one 64-key page at a time. For each 16-key tile of the page every lane loads its token's 32 dims (``lane_div``
selects the K segment, ``lane_mod`` the key column), runs the 16x16x128 FP8 MFMAs for the workgroup's rows, folds
``relu(x) * w`` over the 32 heads and four lane groups (shuffle_xor 16 then 32), multiplies the key's fp32 scale, and the
``lane_div == tile`` lanes store the tile's 16 logits. Whole 16-key tiles are stored; tokens past the key array are not.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.primitive import range_constexpr
from flydsl.expr.typing import Float8E4M3FN, T

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from ..fp8_paged_score_topk_d128_h32_top2048._wave import F, I, I64, global_i32, vop
from flydsl.expr.typing import Vector as Vec

HEADS = 32
DIM = 128
MAX_OUT_BYTES = 0x7FFFFFF0
NEUTRAL = 0x7F7F7F7F


def _concat4(lo, hi):
    return Vec(lo).shuffle(Vec(hi), list(range(8)))


@launcher
def compile_score_rows(rows_per_cta: int, waves: int):
    R = rows_per_cta

    @flyc.kernel(known_block_size=[waves * 64, 1, 1])
    def score_rows_kernel(
        arg_q: fx.Int64,
        arg_w: fx.Int64,
        arg_kv: fx.Int64,
        arg_kvs: fx.Int64,
        arg_ks: fx.Int64,
        arg_ke: fx.Int64,
        arg_out: fx.Int64,
        i32_stride: fx.Int32,
        i32_rows: fx.Int32,
        i32_tokens: fx.Int32,
        i32_groups: fx.Int32,
        i32_splits: fx.Int32,
    ):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = I(rocdl.readfirstlane(T.i32, tx // 64))
        l = lane & 15
        g = (lane >> 4) & 3
        pid = I(fx.block_idx.x)
        group = pid % i32_groups
        split = pid // i32_groups
        r0 = group * R
        ks_res = buffer_ops.create_buffer_resource_from_addr(arg_ks)
        ke_res = buffer_ops.create_buffer_resource_from_addr(arg_ke)
        rowv, ksv, kev = [], [], []
        for r in range_constexpr(R):
            live = (r0 + r) < i32_rows
            row = fx.min(r0 + r, i32_rows - 1)
            s = I(buffer_ops.buffer_load(ks_res, row, vec_width=1, dtype=I))
            e = I(buffer_ops.buffer_load(ke_res, row, vec_width=1, dtype=I))
            rowv.append(row)
            ksv.append(live.select(s, I(0)))
            kev.append(live.select(e, I(0)))
        min_ks = None
        max_ke = kev[0]
        for r in range_constexpr(R):
            cand = (kev[r] > 0).select(ksv[r], I(0x7FFFFFFF))
            min_ks = cand if min_ks is None else fx.min(min_ks, cand)
            if r:
                max_ke = fx.max(max_ke, kev[r])
        page_lo = min_ks // 64
        page_hi = (max_ke + 63) // 64
        per_split = (fx.max(page_hi - page_lo, I(0)) + i32_splits - 1) // i32_splits
        p_lo = page_lo + split * per_split
        p_hi = fx.min(p_lo + per_split, page_hi)
        if p_lo < p_hi:
            q_r = buffer_ops.create_buffer_resource_from_addr(arg_q)
            w_r = buffer_ops.create_buffer_resource_from_addr(arg_w)
            out_r = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=MAX_OUT_BYTES)
            mfma = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, Float8E4M3FN))
            ident = I(NEUTRAL)
            q_ops, w_l = [], []
            for r in range_constexpr(R):
                row = rowv[r]
                ops = []
                for mi in range_constexpr(2):
                    head = row * HEADS + mi * 16 + l
                    frag = fx.make_rmem_tensor(8, I)
                    w0 = head * 32 + g * 8
                    lo = Vec(buffer_ops.buffer_load(q_r, w0, vec_width=4, dtype=I))
                    hi = Vec(buffer_ops.buffer_load(q_r, w0 + 4, vec_width=4, dtype=I))
                    frag.store(_concat4(lo, hi))
                    ops.append(frag)
                q_ops.append(ops)
                wl = []
                for mi in range_constexpr(2):
                    w4 = Vec(buffer_ops.buffer_load(w_r, row * HEADS + mi * 16 + g * 4, vec_width=4, dtype=T.f32))
                    wl.append([fx.Float32(w4[e]) for e in range(4)])
                w_l.append(wl)

            def score_page(page):
                base_tok = page * 64
                for tt in range_constexpr(4):
                    tok0 = base_tok + tt * 16
                    if tok0 < i32_tokens:
                        tok = tok0 + l
                        tokc = fx.min(tok, i32_tokens - 1)
                        addr = arg_kv + I64(tokc) * I64(DIM) + I64(g * 32)
                        b_frag = fx.make_rmem_tensor(8, I)
                        b_frag.store(_concat4(
                            Vec(global_i32(addr, 4, True)), Vec(global_i32(addr + I64(16), 4, True))
                        ))
                        kscale = I(Vec(global_i32(arg_kvs + I64(tokc) * I64(4), 1))[0]).bitcast(F)
                        for r in range_constexpr(R):
                            accs = []
                            for mi in range_constexpr(2):
                                acc = fx.make_rmem_tensor(4, F)
                                acc.store(fx.full(4, 0.0, F))
                                fx.gemm(mfma, acc, q_ops[r][mi], b_frag, acc, scale_a=ident, scale_b=ident)
                                accs.append(fx.Vector(acc.load()))
                            total = None
                            for mi in range_constexpr(2):
                                for e in range_constexpr(4):
                                    t = fx.Float32(fx.max(F(accs[mi][e]), F(0.0)))
                                    wv = w_l[r][mi][e]
                                    total = vop("v_mul_f32 $0, $1, $2", t, wv) if total is None else vop(
                                        "v_fma_f32 $0, $1, $2, $3", t, wv, total
                                    )
                            total = total * kscale
                            total = total + total.shuffle_xor(16, 64)
                            total = total + total.shuffle_xor(32, 64)
                            if (g == tt) & (tok < i32_tokens):
                                buffer_ops.buffer_store(total, out_r, rowv[r] * i32_stride + tok)

            n_pages = (p_hi - p_lo - wave + (waves - 1)) // waves
            for it in range(fx.Index(0), fx.Index(n_pages), fx.Index(1)):
                score_page(p_lo + wave + I(it) * waves)

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_w: fx.Int64,
        arg_kv: fx.Int64,
        arg_kvs: fx.Int64,
        arg_ks: fx.Int64,
        arg_ke: fx.Int64,
        arg_out: fx.Int64,
        i32_stride: fx.Int32,
        i32_rows: fx.Int32,
        i32_tokens: fx.Int32,
        i32_groups: fx.Int32,
        i32_splits: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        score_rows_kernel(
            arg_q, arg_w, arg_kv, arg_kvs, arg_ks, arg_ke, arg_out,
            i32_stride, i32_rows, i32_tokens, i32_groups, i32_splits,
        ).launch(grid=(I64(grid_x), 1, 1), block=(waves * 64, 1, 1), stream=stream)

    return launch
