# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_softmax.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Online softmax (fp32, log2 domain, fixed reference with an overflow guard) as VALU closures, and the causal mask."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import _rocdl_ops_gen as _rocdl_ops
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .op_gemm import DIM_BLOCKS, KEY_BLOCKS, KEY_GROUPS, ROW_BLOCKS
from .pipeline import DualwaveFp8KernelContext, _anchor_v_o, _bitcast_f32, _bitcast_i32, _read_exec_i64, reduce_rows

# Bounded phases (log2 units): with every score at most about REF_ROOM above the reference, P and the sums of 2^20 keys
# stay in fp32's range. The reference may lie up to REF_RAISE above the first tile's max, whose keys stay normal.
REF_ROOM, REF_RAISE = 90.0, 80.0
ROOM_LIMIT_BITS = 0x42B60000  # REF_ROOM + 1 in fp32: a reference raised to REF_ROOM may be rounded to just below it
SUM_LIMIT_BITS = 0x43800000  # 2^8 in fp32: a tile whose sums stay below keeps its reference


def pack_bf16(lo, hi):
    """Two fp32 -> one dword of bf16 (RNE), as an op LLVM knows: it keeps the wait states around it. Not
    ``rocdl.cvt_pk_bf16_f32``, which is inline asm."""
    v = as_mlir_value(Vec.from_elements([fx.Float32(lo), fx.Float32(hi)], fx.Float32))
    return fx.Int32(Vec(_arith.truncf(T.vec(2, T.bf16), v)).bitcast(fx.Int32)[0])


def row_sum_mfma(ones, p_words, acc):
    """acc[lane][0..3] += sum of the lane's four bf16 ``p_words``."""
    i16x4 = lambda v: as_mlir_value(Vec(v).bitcast(fx.Int16).ir_value())
    return _rocdl_ops.mfma_f32_4x4x4bf16_1k(
        T.vec(4, T.f32), i16x4(ones), i16x4(p_words), acc, 0, 0, rocdl._blgp_attr(0)).result


class DualwaveFp8SoftmaxHelper(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def _causal_mask(self, v_s, tile_idx, lim_rows):
        """The scores of tile ``tile_idx``, keys past each row's last visible position ``lim_rows[b]`` at -inf."""
        neg_inf = fx.Int32(self.traits.NEG_INF_F32_BITS)
        out = list(v_s)
        for b in range_constexpr(ROW_BLOCKS):
            rel = fx.Int32(lim_rows[b]) - fx.Int32(tile_idx) * self.traits.BLOCK_N - fx.Int32(self.lane_q) * 4
            for k in range_constexpr(KEY_BLOCKS):
                s = Vec(v_s[ROW_BLOCKS * k + b])
                vals = [(rel < fx.Int32(16 * k + e)).select(neg_inf, fx.Int32(_bitcast_i32(s[e])))
                        for e in range_constexpr(4)]
                out[ROW_BLOCKS * k + b] = Vec.from_elements(
                    [_bitcast_f32(v) for v in vals], fx.Float32).ir_value()
        return out

    def causal_mask_if_needed(self, v_s, tile, lims=None):
        """Mask one 64-key tile under a scalar-uniform branch, taken only where the tile reaches past this wave's
        first row's last visible key. ``lims``: (wave minimum, one a row block) last visible position in the tile's
        position space (default: the causal position of the row in the cache)."""
        kv_end_pos = (fx.Int32(tile) + 1) * self.traits.BLOCK_N
        if lims is None:
            # q_row_i32 is set by init_q_row (after helper construction): read it from the live ctx
            lims = (self.ctx_ref.q_start_pos_i32 + self.delta_i32,
                    [r + self.delta_i32 for r in self.ctx_ref.q_rows_i32])
        lim_min, lim_rows = lims

        @flyc.jit
        def _run(v_s, tile=tile, kv_end_pos=kv_end_pos):
            r = list(v_s)
            if fx.Int32(lim_min) < kv_end_pos:
                r = self._causal_mask(v_s, tile, lim_rows)
            return r

        return _run(v_s)

    def floor_masked_max(self, row_max):
        return fx.maxnumf(row_max, self.c_neg_floor)

    def scale_o(self, v_o, scale):
        """O[dim block, row block] *= ``scale[row block]`` in place."""
        for d in range_constexpr(DIM_BLOCKS):
            for b in range_constexpr(ROW_BLOCKS):
                v_o[ROW_BLOCKS * d + b] = Vec(v_o[ROW_BLOCKS * d + b]) * fx.full(4, fx.Float32(scale[b]), fx.Float32)

    def anchor_v_o(self, v_o):
        return _anchor_v_o(v_o)

    def _tile_max(self, v_s):
        lane = []
        for b in range(ROW_BLOCKS):
            m = None
            for k in range(KEY_BLOCKS):
                for e in range(4):
                    x = fx.Float32(Vec(v_s[ROW_BLOCKS * k + b])[e])
                    m = x if m is None else fx.maxnumf(m, x)
            lane.append(m)
        return [self.floor_masked_max(m) for m in reduce_rows(lane, fx.maxnumf)]

    def reference(self, v_s, m_row):
        """The softmax's reference at the start of a phase, a value per row block: the max of its first tile, or
        ``m_row`` where an earlier phase has set one. P may exceed 1: bf16 has fp32's exponent range."""
        tile = self._tile_max(v_s)
        return [(fx.Float32(m_row[b]) > fx.Float32(-1.0e30)).select(fx.Float32(m_row[b]), fx.Float32(tile[b]))
                for b in range(ROW_BLOCKS)]

    def bound(self, q_ops, m_row, m_prev):
        """Before a phase's loop: can no score of a row pass fp32's range over its reference? By Cauchy-Schwarz a score
        is at most |q| k_norm, ``k_norm`` being the caller's limit on a key row's norm (0: none). Returns (wave-uniform
        flag, m): where the flag holds, m lies within REF_ROOM of the bound. ``m_prev``: the reference before the phase."""
        top = []
        for b in range(ROW_BLOCKS):
            n = self.c_zero_f
            for s in range(len(q_ops)):
                v = Vec(q_ops[s][b]).bitcast(fx.BFloat16)
                for e in range(8):
                    x = fx.BFloat16(v[e]).to(fx.Float32)
                    n = fx.fma(x, x, n)
            top.append(n)
        lim, m, ok = as_mlir_value(fx.Int32(ROOM_LIMIT_BITS)), [], None
        for b, n in enumerate(reduce_rows(top, lambda a, b: fx.Float32(a) + fx.Float32(b))):
            m0 = fx.Float32(m_row[b])
            span = fx.Float32(fx.sqrt(fx.Float32(n))) * self.k_norm * self.c_logit_scale_new - m0 * self.c_logit_scale
            # O and l are sums of weights over the reference: it changes only while they are zero, so not here if an
            # earlier phase has set it, or together with them (``_redo``)
            most = (fx.Float32(m_prev[b]) > fx.Float32(-1.0e30)).select(self.c_zero_f, fx.Float32(REF_RAISE))
            # a whole number of log2 units: the weight of the first tile's largest key stays an exact power of two
            up = fx.ceil(fx.minnumf(fx.maxnumf(span - fx.Float32(REF_ROOM), self.c_zero_f), most))
            m.append(m0 + up / self.c_logit_scale)
            # unsigned compare of the bits: a NaN and a negative span (a score above its bound, so ``k_norm`` is wrong)
            # lie above the limit, whatever the fast-math flags
            bits = as_mlir_value(fx.Int32(_bitcast_i32(span - up)))
            t = _arith.cmpi(_arith.CmpIPredicate.ule, bits, lim)
            ok = t if ok is None else _arith.andi(ok, t)
        fits = fx.Boolean(fx.Int64(rocdl.ballot(T.i64, ok)) == fx.Int64(_read_exec_i64()))
        fits = fits & (self.k_norm > self.c_zero_f)
        return fits, [fits.select(m[b], fx.Float32(m_row[b])) for b in range(ROW_BLOCKS)]

    def shift(self, m_row):
        """The addend of a scaled score, per row block."""
        return [self.c_zero_f - self.c_logit_scale * fx.Float32(m) for m in m_row]

    def softmax_chunks(self, v_s, nsm, out, l_row=None):
        """One tile's softmax as a list of small ``(cycles, VALU closure)``, run in order between the MFMAs of the
        other GEMMs. ``nsm`` (``shift``): a value per row block. ``out`` receives ``p_ops`` (four bf16x8 PV
        operands, [key group, row block]) and ``sum``: this lane's part of the rows' sums, plus ``l_row`` if given."""
        st, rows = {}, range(ROW_BLOCKS)
        score = lambda k, b: Vec(v_s[ROW_BLOCKS * k + b])
        out.update(p_ops=[None] * (KEY_GROUPS * ROW_BLOCKS))

        # The row sum of the bf16-rounded P that PV multiplies, on 4x4x4 (x 16 blocks) MFMAs: A = ones, B = P, so every
        # register of C holds the sum over the lane's own four values. The rounding then cancels between numerator and
        # denominator where a few keys dominate a row.
        ones = Vec.from_elements([fx.Int32(0x3F803F80)] * 2, fx.Int32).bitcast(fx.BFloat16)
        acc = [as_mlir_value(self.c_zero_v4f32)] * ROW_BLOCKS

        def c_key(j, b, i):
            """One key: scale, exp2. Single FP32 ops: a packed one cannot issue beside an MFMA."""
            s = fx.Float32(score(2 * j + i // 4, b)[i % 4])
            x = fx.fma(s, fx.Float32(self.c_logit_scale), fx.Float32(nsm[b]), fastmath=self.fm_fast)
            st["p", b, i] = x.exp2(fastmath="afn")

        def c_pack(j, b, h):
            st["w", b, h] = pack_bf16(st["p", b, 2 * h], st["p", b, 2 * h + 1])
            if h % 2:
                acc[b] = row_sum_mfma(ones, Vec.from_elements([st["w", b, h - 1], st["w", b, h]], fx.Int32), acc[b])
            if h == 3:
                words = Vec.from_elements([st["w", b, i] for i in range(4)], fx.Int32)
                out["p_ops"][ROW_BLOCKS * j + b] = words.ir_value()

        def c_sum():
            out["sum"] = [fx.Float32(Vec(acc[b])[0]) for b in rows]
            if l_row is not None:
                out["sum"] = self._add(l_row, out["sum"])

        chunks = []
        for j in range(KEY_GROUPS):
            for b in rows:
                for h in range(4):
                    chunks += [(12, lambda j=j, b=b, i=i: c_key(j, b, i)) for i in (2 * h, 2 * h + 1)]
                    chunks.append((8, lambda j=j, b=b, h=h: c_pack(j, b, h)))
        return chunks + [(0 if l_row is None else 8, c_sum)]

    @staticmethod
    def _add(a, b):
        """One add a row block in a fixed order (no reassociation by the compiler)."""
        raw = lambda x: as_mlir_value(fx.Float32(x))
        return [fx.Float32(_arith.addf(raw(x), raw(y))) for x, y in zip(a, b)]

    def settle(self, v_s, m_row, l_row, v_o, sm):
        """After a tile's softmax, before its PV. While no lane's sum of 16 weights passes 2^8, the reference stands.
        Otherwise (a score far above it, or a sum that is not finite) the tile is redone from its scores with the
        running max, and O and l move to the new reference. Returns (m, l, O, P)."""
        bits = [as_mlir_value(fx.Int32(_bitcast_i32(x))) for x in sm["sum"]]
        limit = as_mlir_value(fx.Int32(SUM_LIMIT_BITS))
        # unsigned compare of the bits: infinities and NaNs lie above every finite limit, whatever the fast-math flags
        ok = [_arith.cmpi(_arith.CmpIPredicate.ule, x, limit) for x in bits]
        ballot = rocdl.ballot(T.i64, _arith.andi(ok[0], ok[1]))
        fine = fx.Boolean(fx.Int64(ballot) == fx.Int64(_read_exec_i64()))
        redo, raw = self._redo, as_mlir_value

        @flyc.jit
        def _run(v_s, m_row, l_row, v_o, p, t, fine=fine):
            r = [raw(x) for x in list(m_row) + list(l_row) + list(t) + list(p) + list(v_o)]
            if fx.Boolean(llvm.intr_expect(raw(fine), fx.Boolean(True).ir_value())):
                pass
            else:
                r = redo(v_s, m_row, l_row, v_o)
            return r

        r = _run(v_s, m_row, l_row, v_o, sm["p_ops"], sm["sum"])
        n = 6 + KEY_GROUPS * ROW_BLOCKS
        return [fx.Float32(r[0]), fx.Float32(r[1])], self._add(r[2:4], r[4:6]), list(r[n:]), list(r[6:n])

    def _redo(self, v_s, m_row, l_row, v_o):
        tile = self._tile_max(v_s)
        m = [fx.maxnumf(fx.Float32(m_row[b]), fx.Float32(tile[b])) for b in range(ROW_BLOCKS)]
        corr = [fx.Float32((fx.Float32(m_row[b]) - m[b]) * self.c_logit_scale).exp2(fastmath="afn")
                for b in range(ROW_BLOCKS)]
        o, out = list(v_o), {}
        self.scale_o(o, corr)
        for _, c in self.softmax_chunks(v_s, self.shift(m), out):
            c()
        l = [fx.Float32(l_row[b]) * corr[b] for b in range(ROW_BLOCKS)]
        return [as_mlir_value(x) for x in m + l + out["sum"] + out["p_ops"] + o]
