# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Portions adapted from AITER (https://github.com/ROCm/aiter), aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py.
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Scores one chunk of a sequence's keys for a tile of its query rows into LDS as order-preserving int32 keys.

The FP8 MFMA fragment layout, the LDS page addressing and the head fold came from AITER's gfx950 FP8 paged MQA-logits kernel.

One wave walks 64-key steps (one 64-token preshuffled cache page a step) of the chunk. For each 16-key MFMA tile of
the page, every lane (``lane_div = lane >> 4`` = K segment, ``lane_mod = lane & 15`` = key column) loads its key token's
32 dims (two 16-byte chunks of the 16x16 shuffled page), runs the two 16x16x128 FP8 MFMAs (two 16-head tiles) per row,
folds ``relu(x) * w`` over the 32 heads and the four lane groups (shuffle_xor 16 then 32), multiplies the key scale
and stores the order-preserving key of the logit at the tile's 16 positions. Keys at or past a row's bound are
INT_MIN.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import rocdl
from flydsl.expr.primitive import range_constexpr
from flydsl.expr.typing import Float8E4M3FN, T
from flydsl.expr.typing import Vector as Vec

from ._wave import F, I, I64, INT_MIN, global_i32, relu2, score_key, store_lds, vop

HEADS = 32
SPEC_SIZES = (512, 1024, 1536, 2048)
NEUTRAL = 0x7F7F7F7F


@dataclass
class Scorer:
    """The kernel's values a scoring call reads: operand addresses, the sequence's page table row and rows."""

    wave: object
    lane: object
    q: object
    qs: object
    kv: object
    kvs: object
    bt: object
    w: object
    bt_stride: object
    page_stride: object
    last_page: object
    seq: object
    first: object
    last: object
    ends: list
    max_end: object
    spec: object = None


def _ld8(addr, words=4):
    """16 bytes at a 64-bit global byte address as an i32 vector (word count 4)."""
    return Vec(global_i32(addr, words, True))


def _concat(lo, hi):
    return Vec(lo).shuffle(Vec(hi), list(range(8)))


@flyc.jit
def score_chunk(sc, rows, cmax, num_waves, cb, cc, field, base):
    """Scores keys ``[cc * cb, (cc + 1) * cb)`` of the tile's ``rows`` rows into ``field.ptr[base + r*cmax + key]``."""
    wave, lane = sc.wave, sc.lane
    l = lane & 15
    g = (lane >> 4) & 3
    steps = max(1, cmax // 64 // num_waves)
    q_r = buffer_ops.create_buffer_resource_from_addr(sc.q, num_records_bytes=fx.Int64(sc.last + 1) * (HEADS * 128))
    w_r = buffer_ops.create_buffer_resource_from_addr(sc.w, num_records_bytes=fx.Int64(sc.last + 1) * (HEADS * 4))
    bt_r = buffer_ops.create_buffer_resource_from_addr(sc.bt)
    mfma = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, Float8E4M3FN))
    ident = I(NEUTRAL)
    q_ops, w_l = [], []
    for r in range_constexpr(rows):
        row = fx.min(sc.first + r, sc.last - 1)
        ops = []
        for mi in range_constexpr(2):
            frag = fx.make_rmem_tensor(8, I)
            base_q = row * (HEADS * 128) + (mi * 16 + l) * 128 + g * 32
            frag.store(_concat(_ld8(sc.q + I64(base_q), 4), _ld8(sc.q + I64(base_q + 16), 4)))
            ops.append(frag)
        q_ops.append(ops)
        wl = []
        for mi in range_constexpr(2):
            w4 = fx.Vector(buffer_ops.buffer_load(w_r, row * HEADS + mi * 16 + g * 4, vec_width=4, dtype=T.f32))
            wl.append([fx.Float32(w4[e]) for e in range(4)])
        w_l.append(wl)
    nst = (fx.max(fx.min(sc.max_end - cc * cb, cb), I(0)) + 63) // 64
    step0 = cc * (cb // 64)

    def load_page(k):
        st = fx.min(step0 + wave + k * num_waves, step0 + fx.max(nst - 1, I(0)))
        if fx.const_expr(k == 0 and sc.spec is not None):
            page = sc.spec[-1]
            for size, entry in reversed(list(zip(SPEC_SIZES, sc.spec))[:-1]):
                page = (cb == I(size)).select(entry, page)
        else:
            page = I(buffer_ops.buffer_load(bt_r, sc.seq * sc.bt_stride + st, vec_width=1, dtype=I))
        return I(rocdl.readfirstlane(T.i32, fx.min(fx.max(page, I(0)), sc.last_page)))

    depth = 1 if rows >= 4 else 2
    pages = [load_page(k) for k in range(min(depth, steps))]
    for k in range_constexpr(steps):
        page = pages[k % depth]
        if (wave + k * num_waves) < nst:
            kvb = sc.kv + I64(page) * I64(sc.page_stride)
            for tt in range_constexpr(4):
                tok = tt * 16 + l
                lo_addr = kvb + I64((tt * 2048 + g * 512 + l * 16))
                b_pack = _concat(_ld8(lo_addr, 4), _ld8(lo_addr + I64(256), 4))
                b_frag = fx.make_rmem_tensor(8, I)
                b_frag.store(b_pack)
                kscale = I(Vec(global_i32(kvb + I64(8192 + tok * 4), 1))[0]).bitcast(F)
                for r in range_constexpr(rows):
                    accs = []
                    for mi in range_constexpr(2):
                        acc = fx.make_rmem_tensor(4, F)
                        acc.store(fx.full(4, 0.0, F))
                        fx.gemm(mfma, acc, q_ops[r][mi], b_frag, acc, scale_a=ident, scale_b=ident)
                        accs.append(fx.Vector(acc.load()))
                    total = None
                    for mi in range_constexpr(2):
                        for e in range_constexpr(4):
                            t = relu2(accs[mi][e])
                            wv = w_l[r][mi][e]
                            total = vop("v_mul_f32 $0, $1, $2", t, wv) if total is None else vop(
                                "v_fma_f32 $0, $1, $2, $3", t, wv, total
                            )
                    total = total * kscale
                    total = total + total.shuffle_xor(16, 64)
                    total = total + total.shuffle_xor(32, 64)
                    key = (wave + k * num_waves) * 64 + tt * 16 + l
                    okey = ((cc * cb + key) < sc.ends[r]).select(score_key(total.bitcast(I)), I(INT_MIN))
                    if g == tt:
                        store_lds(field, base + r * cmax + key, okey)
        elif (wave + k * num_waves) * 64 < cb:
            for tt in range_constexpr(4):
                key = (wave + k * num_waves) * 64 + tt * 16 + l
                if g == tt:
                    for r in range_constexpr(rows):
                        store_lds(field, base + r * cmax + key, I(INT_MIN))
        if k + depth < steps:
            pages[k % depth] = load_page(k + depth)
