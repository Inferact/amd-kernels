# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The k-step Markov draft chain of a speculator (k = 6 or 8, vocabulary 262144), every row (request) of the batch, in
one persistent launch.

Adapted from ``markov_chain_gumbel_bf16_v129280_r256_s5/kernel.py`` (same tile math, noise, step exchange and epoch
protocol); what changes with the 262144-column vocabulary: 256 workgroups (one per CU) of two 512-column tiles each.
Tile 0 (columns 512 w ..) keeps its ``markov_w2`` rows in registers across the steps as before; the registers are full,
so tile 1 (columns 512 (w + 256) ..) streams its ``markov_w2`` rows every step, 16 columns (one 32-dword group per
lane) at a time with the next group's loads in flight while one group's bias, noise and argmax run (after step 0 the
128 MB of ``markov_w2`` come from the LLC). The workgroup's winner is the maximum over both tiles (lowest column on
ties); the exchange entries hold the column in 18 bits and the tag in the top 14, and the readers break ties by column
(workgroup order is not column order here). Everything else is the v129280 kernel's: see its docstring.
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .reference import R, TILE, V

F, I = fx.Float32, fx.Int32
NWG = 256  # workgroups, one per CU
NT = NWG  # exchange entries per (step, row): one per workgroup
TPW = V // (TILE * NWG)  # tiles per workgroup (2)
assert TPW * TILE * NWG == V
NWAVE = TILE // 64  # 8
ESTRIDE = R * 2 + 16  # LDS bytes of an E row (padded against bank conflicts)
BIG = 1 << 30
AHEAD = 2  # row fragments of base logits loaded ahead
NEG_INF = float("-inf")
NEG_INF_BITS = -8388608
LARGE = 0x7FFFFFF0  # buffer extent that keeps a masked offset (0x7FFFFFFF) out of range
_C = [float(struct.unpack("<f", struct.pack("<f", 1.0 / k))[0]) for k in range(1, 9)]


def _fbits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


_LN2_HI, _LN2_LO = _fbits(0x3F317217), _fbits(0x3377D1CF)


def _i32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def _log_normal(x):
    """Triton's ``tl.log`` (LLVM's llvm.log.f32 expansion on gfx950) for finite x >= 2^-126."""
    y = fx.math.log2(x, fastmath=fx.FastMathFlags.afn)
    r0 = y * F(_LN2_HI)
    f0 = fx.math.fma(y, F(_LN2_HI), r0 * F(-1.0))
    f1 = fx.math.fma(y, F(_LN2_LO), f0)
    return fx.math.fma(y, F(_LN2_HI), f1)


def _lshr(x, s):
    return (x >> s) & ((1 << (32 - s)) - 1)


def _rotl(x, s):
    return (x << s) | _lshr(x, 32 - s)


def _mix(h, key, key_c1=None):
    key = key * _i32(0xCC9E2D51) if key_c1 is None else key_c1
    key = _rotl(key, 15)
    key = key * _i32(0x1B873593)
    h = h ^ key
    h = _rotl(h, 13)
    return (h << 2) + h + _i32(0xE6546B64)


def _fmix(h):
    h = h ^ _lshr(h, 16)
    h = h * _i32(0x85EBCA6B)
    h = h ^ _lshr(h, 13)
    h = h * _i32(0xC2B2AE35)
    return h ^ _lshr(h, 16)


def _noise(h0, col_c1):
    """fp32 Gumbel noise of the vocab id whose product with 0xCC9E2D51 is ``col_c1`` (vLLM's fp32 draw)."""
    r = _fmix(_mix(h0, None, col_c1) ^ 16)
    u = _lshr(r, 16).to(F) * F(1.52587890625e-05) + ((r & 0xFFFF).to(F) + F(0.5)) * F(2.3283064365386963e-10)
    p = F(_C[7])
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = fx.math.fma(u, p, F(_C[k - 1]))
    series = (u * F(-1.0)) * p
    one_m = F(1.0) - u
    direct = _log_normal(F(_arith.MaxNumFOp(fx.as_ir_value(one_m), fx.as_ir_value(F(5.960464477539063e-08))).result))
    l1 = (u < F(0.25)).select(series, direct)
    return _log_normal(l1 * F(-1.0)) * F(-1.0)


def _dpp(src, ctrl, old=None, bank_mask=0xF):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    full = old is None and bank_mask == 0xF
    return I(_rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(src), ctrl, 0xF, bank_mask, full))


def _swap(op, v):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False)
    return I(_llvm.extractvalue(T.i32, res, [0])), I(_llvm.extractvalue(T.i32, res, [1]))


def _xor_lane(v, m, upper):
    """Lane ``l ^ m`` of the wave as an i32; ``upper``: this lane's bit m set (m = 16, 32)."""
    if m == 1:
        return _dpp(v, 0xB1)
    if m == 2:
        return _dpp(v, 0x4E)
    if m == 4:
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)
    a, b = _swap(_rocdl_ops.permlane16_swap if m == 16 else _rocdl_ops.permlane32_swap, v)
    return upper.select(a, b)


def _comb(v1, i1, v2, i2):
    """Keep (v1, i1) iff v1 > v2 or (v1 == v2 and i1 < i2): the maximum, lowest id first."""
    keep = (v1 > v2) | ((v1 == v2) & (i1 < i2))
    return keep.select(v1, v2), keep.select(i1, i2)


def _lds_ptr(byte_addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int64(byte_addr)))


def _unpack(w, k):
    """Element k (0..1) of a packed bf16 pair as fp32."""
    return ((w << 16) if k == 0 else (w & -65536)).bitcast(F)


def _row_params(idr, tr, sdr, pr, row, rok, i32_idxs, i32_idxe, i32_poss, step, i32_pos_add):
    """(slot or -1, temperature, murmur prefix h0) of request row ``row`` at draft ``step``: the noise state of its
    draws (``h0`` is the hash after the seed, the position and the salt; only the vocab id is left to mix in)."""
    slot = I(buffer_ops.buffer_load(idr, row * i32_idxs + step * i32_idxe, vec_width=1, dtype=I, mask=rok))
    valid = rok & (slot >= 0)
    slot0 = valid.select(slot, I(0))
    temp = valid.select(I(buffer_ops.buffer_load(tr, slot0, vec_width=1, dtype=I)).bitcast(F), F(0.0))
    sd = Vec(buffer_ops.buffer_load(sdr, slot0 * 2, vec_width=2, dtype=I))
    seed_hi = I(sd[1]) ^ step  # spec_step_seed
    pos_lo = I(buffer_ops.buffer_load(pr, (row * i32_poss + step) * 2, vec_width=1, dtype=I, mask=rok))
    h0 = _mix(_mix(_mix(I(0), I(sd[0])), seed_hi), pos_lo + i32_pos_add)
    return valid.select(slot, I(-1)), temp, h0


SYS = 0x11  # sc0 sc1: system scope
HALF = 16  # winners of the tiles a lane loads at once
GB = 4  # E chunks a thread gathers at once


def _sb():
    fx.rocdl.sched_barrier(0)


def compile_markov_chain(nrf: int, nspec: int):
    NSPEC = nspec
    NROW = 16 * nrf  # rows of the buffers; the row loop runs over the rows of the call
    SUB = max(1, 64 // NROW)  # lanes per row in the winner reduction
    NSL = NWAVE * SUB  # tile slices of the winner reduction
    TPS = (NT + NSL - 1) // NSL  # tiles a lane takes
    QF = (NT - NSL) // NSL + 1  # slice entries q < QF are valid tiles for every lane
    RG = (NROW + 63) // 64  # row groups of the winner reduction (lane = row)
    nch = NROW * 32 // (64 * NWAVE)  # 16-byte chunks of E a thread gathers
    name = f"markov_chain_v262144_r256_s{NSPEC}_nrf{nrf}"

    @fx.struct
    class Shared:
        e: fx.Array[fx.Uint8, NROW * ESTRIDE, 16]
        mv: fx.Array[fx.Int32, NROW * NWAVE]
        mi: fx.Array[fx.Int32, NROW * NWAVE]
        rv: fx.Array[fx.Int32, NROW * NSL + 1]
        ri: fx.Array[fx.Int32, NROW * NSL + 1]
        tok: fx.Array[fx.Int32, NROW + 1]
        prm: fx.Array[fx.Int32, (NSPEC + 1) * NROW * 4 + 4]

    @flyc.kernel(name=name, known_block_size=[64 * NWAVE, 1, 1])
    def kernel(
        arg_w2: fx.Int64,  # bf16 [V, R]
        arg_w1: fx.Int64,  # bf16 [V, R]
        arg_ids: fx.Int64,  # input_ids: token of the anchor index at dword i32_ide * anchor
        i32_ide: fx.Int32,
        arg_anchor: fx.Int64,  # int64 [n]
        arg_tokens: fx.Int64,  # int64 [n, i32_ts]
        i32_ts: fx.Int32,
        arg_base: fx.Int64,  # bf16, row r * NSPEC + step at row stride i32_bs
        i32_bs: fx.Int32,
        arg_cache: fx.Int64,  # bf16 [slots, NSPEC, V]
        arg_idx: fx.Int64,  # request slot of (r, step) at dword r * i32_idxs + step * i32_idxe; < 0: no row
        i32_idxs: fx.Int32,
        i32_idxe: fx.Int32,
        arg_pos: fx.Int64,  # int64 sample position of (r, step) at r * i32_poss + step
        i32_poss: fx.Int32,
        arg_temp: fx.Int64,  # fp32 [slots]
        arg_seed: fx.Int64,  # int64 [slots]
        arg_pvi: fx.Int64,  # int32 [NSPEC, NT, NROW, 2]: tile winners (value bits, column | tag << 17)
        arg_epoch: fx.Int64,  # int32 [1]
        i32_n: fx.Int32,
        i32_pos_add: fx.Int32,
    ):
        tx, tile = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = I(fx.rocdl.readfirstlane(T.i32, tx // 64))
        nl = lane % 16
        gl = lane // 16
        lds_base = I(fx.ptrtoint(smem.e.ptr))
        v0 = tile * TILE + wave * 64
        v1 = (tile + NWG) * TILE + wave * 64
        epr = buffer_ops.create_buffer_resource_from_addr(arg_epoch, num_records_bytes=4)
        epoch = I(buffer_ops.buffer_load(epr, 0, vec_width=1, dtype=I, cache_modifier=SYS))

        # loads in flight together: the tile's markov_w2 rows (registers), the rows' noise state, the anchor tokens
        w2r = buffer_ops.create_buffer_resource_from_addr(arg_w2, num_records_bytes=V * R * 2)
        wv = [[Vec(buffer_ops.buffer_load(w2r, (v0 + vf * 16 + nl) * (R // 2) + gl * 32 + kk * 4, vec_width=4,
                                          dtype=I)) for kk in range_constexpr(8)] for vf in range_constexpr(4)]
        idr = buffer_ops.create_buffer_resource_from_addr(arg_idx, num_records_bytes=LARGE)
        tr = buffer_ops.create_buffer_resource_from_addr(arg_temp, num_records_bytes=LARGE)
        sdr = buffer_ops.create_buffer_resource_from_addr(arg_seed, num_records_bytes=LARGE)
        pr = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=LARGE)
        for i in range_constexpr((NSPEC * NROW + 64 * NWAVE - 1) // (64 * NWAVE)):
            pidx = tx + 64 * NWAVE * i
            prow = pidx % NROW
            pstep = pidx // NROW
            sl, tp, h0 = _row_params(idr, tr, sdr, pr, prow, (prow < i32_n) & (pstep < NSPEC), i32_idxs, i32_idxe,
                                     i32_poss, pstep, i32_pos_add)
            po = (pidx < NSPEC * NROW).select(pidx * 4, I((NSPEC + 1) * NROW * 4))
            smem.prm.ptr[po] = sl
            smem.prm.ptr[po + 1] = tp.bitcast(I)
            smem.prm.ptr[po + 2] = h0

        idsr = buffer_ops.create_buffer_resource_from_addr(arg_ids, num_records_bytes=LARGE)
        anr = buffer_ops.create_buffer_resource_from_addr(arg_anchor, num_records_bytes=LARGE)
        w1r = buffer_ops.create_buffer_resource_from_addr(arg_w1, num_records_bytes=V * R * 2)
        toks = []
        for i in range_constexpr(nch):
            row = (tx + (64 * NWAVE) * i) // 32
            a = I(buffer_ops.buffer_load(anr, row * 2, vec_width=1, dtype=I, mask=row < i32_n))
            toks.append(I(buffer_ops.buffer_load(idsr, a * i32_ide, vec_width=1, dtype=I, mask=row < i32_n)))

        def gather_e(toks_, live):
            """E rows from markov_w1 into LDS, GB 16-byte chunks per thread at a time (registers)."""
            for b0 in range_constexpr(0, nch, GB):
                evs = []
                for i in range_constexpr(b0, min(b0 + GB, nch)):
                    row = (tx + (64 * NWAVE) * i) // 32
                    evs.append(Vec(buffer_ops.buffer_load(w1r, toks_[i] * (R // 2) + (tx % 32) * 4, vec_width=4,
                                                          dtype=I, mask=(row < i32_n) & live)))
                for i in range_constexpr(b0, min(b0 + GB, nch)):
                    row = (tx + (64 * NWAVE) * i) // 32
                    _llvm.StoreOp(fx.as_ir_value(evs[i - b0]), _lds_ptr(lds_base + row * ESTRIDE + (tx % 32) * 16),
                                  alignment=16)
                _sb()

        def load_w(vf):
            """Tile 1's ``markov_w2`` operand of 16 columns (the lane's 8 k-steps, 32 dwords)."""
            return [Vec(buffer_ops.buffer_load(w2r, (v1 + vf * 16 + nl) * (R // 2) + gl * 32 + kk * 4, vec_width=4,
                                               dtype=I)) for kk in range_constexpr(8)]

        always = fx.Int32(0) == 0
        gather_e(toks, always)
        br = buffer_ops.create_buffer_resource_from_addr(arg_base, num_records_bytes=LARGE)
        cr = buffer_ops.create_buffer_resource_from_addr(arg_cache, num_records_bytes=LARGE)
        pvir = buffer_ops.create_buffer_resource_from_addr(arg_pvi, num_records_bytes=LARGE)
        tkr = buffer_ops.create_buffer_resource_from_addr(arg_tokens, num_records_bytes=LARGE)
        c1_lane = (v0 + gl * 4) * _i32(0xCC9E2D51)
        c1_lane1 = (v1 + gl * 4) * _i32(0xCC9E2D51)
        upper16, upper32 = (lane & 16) != 0, (lane & 32) != 0

        def load_base(s, rf, live, vb):
            brow = (rf * 16 + nl) * NSPEC + s
            return [Vec(buffer_ops.buffer_load(br, (brow * i32_bs + vb + vf * 16 + gl * 4) // 2, vec_width=2, dtype=I,
                                               mask=(rf * 16 + nl < i32_n) & live))
                    for vf in range_constexpr(4)]



        def row_state(s, rf):
            """(slot or -1, temperature, h0) of this lane's row of fragment rf at step s, from the LDS table."""
            o = (s * NROW + rf * 16 + nl) * 4
            return I(smem.prm.ptr[o]), I(smem.prm.ptr[o + 1]).bitcast(F), I(smem.prm.ptr[o + 2])

        def flat_xv(xv):
            return [x for v in xv for x in (v[0], v[1])]

        def unflat_xv(st, o):
            return [Vec.from_elements([I(st[o + vf * 2]), I(st[o + vf * 2 + 1])], I) for vf in range_constexpr(4)]

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()  # the table
        xv0 = load_base(0, 0, always, v0) + load_base(0, 0, always, v1)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()  # E rows of step 0

        for iv, state in range(fx.Index(0), fx.Index(NSPEC), fx.Index(1), init=flat_xv(xv0)):
            s = I(iv)
            carried = [unflat_xv(state, 0), unflat_xv(state, 8)]
            for rv in range(fx.Index(0), fx.Index((i32_n + 15) // 16), fx.Index(1)):
                rf = I(rv)
                row = rf * 16 + nl
                xrs = []
                for tt, vb in ((0, v0), (1, v1)):
                    ld = load_base(s, rf, rf > 0, vb)
                    xrs.append([Vec.from_elements([(rf == 0).select(I(carried[tt][vf][0]), I(ld[vf][0])),
                                                   (rf == 0).select(I(carried[tt][vf][1]), I(ld[vf][1]))], I)
                                for vf in range_constexpr(4)])
                xr = xrs[0]
                w_cur = load_w(0)

                def read_e(kk):
                    return Vec(_llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + row * ESTRIDE + gl * 128 + kk * 16),
                                          alignment=16)).bitcast(fx.BFloat16)

                acc = [Vec.filled(4, 0.0, F) for _ in range_constexpr(4)]
                e_cur = read_e(0)
                for kk in range_constexpr(8):
                    e_next = read_e(kk + 1) if kk < 7 else e_cur
                    for vf in range_constexpr(4):
                        acc[vf] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, F), [wv[vf][kk].bitcast(fx.BFloat16), e_cur, acc[vf], 0, 0, 0]))
                    _sb()
                    e_cur = e_next
                pbs = [Vec(acc[vf].to(fx.BFloat16).bitcast(I)) for vf in range_constexpr(4)]  # typed cast: MFMA hazard
                _sb()
                slot, temp, h0 = row_state(s, rf)
                tz = temp == F(0.0)
                ts = tz.select(F(1.0), temp)
                nmask = tz.select(F(0.0), F(1.0))  # a temperature-0 row takes no noise
                rts = F(1.0) / ts  # correctly rounded: y / ts below is then correctly rounded too (Markstein)
                bv, bi = F(NEG_INF), I(BIG)

                def epilogue(vf, vb, c1, xr_t, pb_t, bv, bi):
                    """bias + base -> cache row, noise, running argmax over the lane's 4 columns of group vf."""
                    col0 = vb + vf * 16 + gl * 4
                    nzr = [_noise(h0, c1 + _i32((vf * 16 + k) * 0xCC9E2D51)) for k in range_constexpr(4)]
                    pb = [I(pb_t[0]), I(pb_t[1])]
                    sums = [_unpack(I(xr_t[vf][k // 2]), k % 2) + _unpack(pb[k // 2], k % 2) for k in range_constexpr(4)]
                    py = [I(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(sums[2 * j]), fx.as_ir_value(sums[2 * j + 1])))
                          for j in range_constexpr(2)]
                    buffer_ops.buffer_store(Vec.from_elements(py, I), cr, ((slot * NSPEC + s) * V + col0) // 2,
                                            mask=slot >= 0)
                    for k in range_constexpr(4):
                        y = _unpack(py[k // 2], k % 2)
                        q0 = y * rts
                        q1 = fx.math.fma(F(-1.0) * ts, q0, y)
                        val = fx.math.fma(nzr[k], nmask, fx.math.fma(q1, rts, q0))
                        better = val > bv
                        bv = better.select(val, bv)
                        bi = better.select(col0 + k, bi)
                    _sb()
                    return bv, bi

                for vf in range_constexpr(4):
                    bv, bi = epilogue(vf, v0, c1_lane, xr, pbs[vf], bv, bi)
                # tile 1: stream its markov_w2 16 columns at a time, the next group's loads in flight
                for vf in range_constexpr(4):
                    w_use = w_cur
                    w_cur = load_w(vf + 1) if vf < 3 else None
                    _sb()
                    acc1 = Vec.filled(4, 0.0, F)
                    for kk in range_constexpr(8):
                        acc1 = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, F), [w_use[kk].bitcast(fx.BFloat16), read_e(kk), acc1, 0, 0, 0]))
                    pb1 = Vec(acc1.to(fx.BFloat16).bitcast(I))
                    _sb()
                    bv, bi = epilogue(vf, v1, c1_lane1, xrs[1], pb1, bv, bi)
                bv = (v0 < V).select(bv, F(NEG_INF))  # a wave past the vocabulary: all columns invalid
                for m in (16, 32):
                    up = upper32 if m == 32 else upper16
                    ov = _xor_lane(bv.bitcast(I), m, up).bitcast(F)
                    oi = _xor_lane(bi, m, up)
                    bv, bi = _comb(bv, bi, ov, oi)
                smem.mv.ptr[(rf * 16 + nl) * NWAVE + wave] = bv.bitcast(I)
                smem.mi.ptr[(rf * 16 + nl) * NWAVE + wave] = bi
                _sb()
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            rr_ok = tx < NROW
            rr_s = rr_ok.select(tx, I(0))
            bv = I(smem.mv.ptr[rr_s * NWAVE]).bitcast(F)
            bi = I(smem.mi.ptr[rr_s * NWAVE])
            for w in range_constexpr(1, NWAVE):
                bv, bi = _comb(bv, bi, I(smem.mv.ptr[rr_s * NWAVE + w]).bitcast(F),
                               I(smem.mi.ptr[rr_s * NWAVE + w]))
            tag = (epoch * 16 + (s + 1)) & 0x3FFF
            buffer_ops.buffer_store(Vec.from_elements([bv.bitcast(I), (bi & 0x3FFFF) | (tag << 18)], I), pvir,
                                    ((s * NT + tile) * NROW + tx) * 2, mask=rr_ok, cache_modifier=SYS)
            _sb()
            live = s + 1 < NSPEC
            nxv0 = load_base(s + 1, 0, live, v0) + load_base(s + 1, 0, live, v1)
            _sb()
            for j in range_constexpr(RG):
                rowl = (lane % NROW if SUB > 1 else lane) + 64 * j
                sub = lane // NROW if SUB > 1 else I(0)
                lr = (lane < NROW * SUB) & (rowl < i32_n)
                # slice entry q is tile q * NSL + wave * SUB + sub: a constant offset from the lane's first
                t_first = wave * SUB + sub
                base_dw = lr.select(((s * NT + t_first) * NROW + rowl) * 2, I(0x1FFFFFFF))
                bv, bi = F(NEG_INF), I(BIG)
                bad = fx.Int64(1)
                while bad != 0:
                    _llvm.inline_asm(None, [], "s_sleep 1", "~{memory}", has_side_effects=True)  # loads stay in loop
                    bv, bi = F(NEG_INF), I(BIG)
                    miss = I(0)
                    for h in range_constexpr((TPS + HALF - 1) // HALF):
                        qs = list(range(h * HALF, min((h + 1) * HALF, TPS)))
                        ents = [Vec(buffer_ops.buffer_load(
                            pvir, base_dw, vec_width=2, dtype=I,
                            mask=(t_first + q * NSL < NT) if q >= QF else None, cache_modifier=SYS,
                            soffset_bytes=q * NSL * NROW * 8)) for q in qs]
                        for q, e in zip(qs, ents):
                            ev_, ew_ = I(e[0]).bitcast(F), I(e[1])
                            okq = t_first + q * NSL < NT  # only used (and kept) for the entries past QF
                            tdiff = (ew_ & _i32(0xFFFC0000)) ^ (tag << 18)
                            miss = miss | (tdiff if q < QF else okq.select(tdiff, I(0)))
                            col_ = ew_ & 0x3FFFF
                            gt = (ev_ > bv) | ((ev_ == bv) & (col_ < bi))
                            better = gt if q < QF else (okq & gt)
                            bv = better.select(ev_, bv)
                            bi = better.select(col_, bi)
                    bad = fx.Int64(fx.rocdl.ballot(T.i64, lr & (miss != 0)))
                rslot = lr.select((wave * SUB + sub) * NROW + rowl, I(NROW * NSL))
                smem.rv.ptr[rslot] = bv.bitcast(I)
                smem.ri.ptr[rslot] = bi
                _sb()
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            rr_n = rr_ok & (tx < i32_n)
            bv = I(smem.rv.ptr[rr_s]).bitcast(F)
            bi = I(smem.ri.ptr[rr_s])
            for w in range_constexpr(1, NSL):
                bv, bi = _comb(bv, bi, I(smem.rv.ptr[w * NROW + rr_s]).bitcast(F), I(smem.ri.ptr[w * NROW + rr_s]))
            bi = (bi < V).select(bi, I(0))  # no winner (NaN or all -inf row): token 0
            buffer_ops.buffer_store(Vec.from_elements([bi, I(0)], I), tkr, (rr_s * i32_ts + s) * 2, mask=rr_n)
            smem.tok.ptr[rr_ok.select(tx, I(NROW))] = bi
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            gather_e([I(smem.tok.ptr[(tx + 64 * NWAVE * i) // 32]) for i in range_constexpr(nch)], live)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            results = yield flat_xv(nxv0)
        if (tile == 0) & (tx == 0):
            buffer_ops.buffer_store(epoch + 1, epr, 0, cache_modifier=SYS)

    @flyc.jit
    def launch_markov_chain(
        arg_w2: fx.Int64, arg_w1: fx.Int64, arg_ids: fx.Int64, i32_ide: fx.Int32, arg_anchor: fx.Int64,
        arg_tokens: fx.Int64, i32_ts: fx.Int32, arg_base: fx.Int64, i32_bs: fx.Int32, arg_cache: fx.Int64,
        arg_idx: fx.Int64, i32_idxs: fx.Int32, i32_idxe: fx.Int32, arg_pos: fx.Int64, i32_poss: fx.Int32,
        arg_temp: fx.Int64, arg_seed: fx.Int64, arg_pvi: fx.Int64, arg_epoch: fx.Int64, i32_n: fx.Int32,
        i32_pos_add: fx.Int32, stream: fx.Stream,
    ):
        kernel(arg_w2, arg_w1, arg_ids, i32_ide, arg_anchor, arg_tokens, i32_ts, arg_base, i32_bs, arg_cache, arg_idx,
               i32_idxs, i32_idxe, arg_pos, i32_poss, arg_temp, arg_seed, arg_pvi, arg_epoch, i32_n,
               i32_pos_add).launch(grid=(NT, 1, 1), block=(64 * NWAVE, 1, 1), stream=stream)

    return launch_markov_chain
