# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The mHC seam (post-mix, gate projection, Sinkhorn gates, collapse, RMSNorm, MXFP8) with coalesced row access.

A workgroup owns a 16-row block x one column split of ``CW = 5120 / KS`` columns, as in ``kernel.py``, but its waves
own whole rows: a wave instruction reads or writes 512 contiguous columns of one row (8 a lane; 256 of two rows at
``CW = 256``) instead of 16 rows x 64 bytes in the projection MFMA's A layout. The post-mix, the collapse, the square
sums and the RMSNorm + MXFP8 epilogue are lane-local in that layout; the new residual also goes to an LDS tile
[stream][row][column] that the projection MFMAs read back in their A layout ((stream, 32-column chunk) pairs dealt to
the waves, the fn operands as in ``kernel.py``). The rows' post / comb / pre mixes are uniform per row and load once,
up front, through the constant address space.

One hand-off a block: every split publishes its partial row (24 mixes, sum R'^2, sum x1^2) and arrives; the last
arrival re-arms the counter (generation + 1) and finishes the gates; every split sums the x1^2 partials in split order
for its rows' rstd, so the outputs do not depend on the arrival order. The new residual is stored after the arrival.
The splits of 8 row blocks are 8 * KS consecutive workgroups, so a block waits only on workgroups dispatched with it:
the grid may exceed the CU count, but 8 * KS workgroups (one a CU) must fit at once.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .kernel import (
    CHUNKS,
    CM_L1_BYPASS,
    DPP_QUAD_SWAP1,
    DPP_QUAD_SWAP2,
    DPP_ROW_ROR4,
    DPP_ROW_ROR8,
    H,
    LOG2E,
    NS,
    PRELOAD_HINTS,
    PSLOT,
    ROW_DW,
    _codes,
    _dpp_f,
    _exp2,
    _maxnum,
    _mfma,
    _pack8,
    _put,
    _rcp,
    _rsq,
    _unpack8,
)


def _dpp2(v, ctrl, row_mask=0xF, old=None):
    from flydsl._mlir.dialects import rocdl as _rocdl_ops

    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(fx.Float32(old).bitcast(fx.Int32))
    r = _rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(fx.Float32(v).bitcast(fx.Int32)), ctrl, row_mask, 0xF, True)
    return fx.Int32(r).bitcast(fx.Float32)


def _half_sum_lane31_63(acc):
    """Row_shr 8/4/2/1 adds and row_bcast 15: lanes 31 / 63 hold the sums of lanes 0-31 / 32-63."""
    for sh in (8, 4, 2, 1):
        acc = acc + _dpp2(acc, 0x110 + sh)
    return _dpp2(acc, 0x142, row_mask=0xA, old=acc) + acc


def _wave_sum_lane63(acc):
    """Row_shr 8/4/2/1 adds, row_bcast 15 / 31: the wave sum is valid in lane 63."""
    acc = _half_sum_lane31_63(acc)
    return acc + _dpp2(acc, 0x143)


def _e8m0_quad(yb):
    """(E8M0 byte as i32, 2^(127 - byte)) of the 32-column group held by four adjacent lanes (8 values each):
    clamp(ceil(log2(amax / 448)) + 127, 0, 254)."""
    a = fx.math.absf(yb[0])
    for v in yb[1:]:
        a = _maxnum(a, fx.math.absf(v))
    a = _maxnum(a, _dpp_f(a, DPP_QUAD_SWAP1))
    a = _maxnum(a, _dpp_f(a, DPP_QUAD_SWAP2))
    a = _maxnum(a, fx.Int32(0x00800000).bitcast(fx.Float32))
    bits = (a / fx.Float32(448.0)).bitcast(fx.Int32)
    up = (bits + 0x7FFFFF) >> 23
    ex = (bits <= 0x00400000).select(fx.Int32(0), (up < 1).select(fx.Int32(1), (up > 254).select(fx.Int32(254), up)))
    return ex, ((254 - ex) << 23).bitcast(fx.Float32)


def _lds_ptr(addr):
    return _llvm.IntToPtrOp(_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(addr))).result


def _sload4(addr):
    """A uniform 16-byte load through the constant address space (s_load_dwordx4): four fp32 in SGPRs."""
    from flydsl.expr.typing import as_ir_value

    p = _llvm.IntToPtrOp(_ir.Type.parse("!llvm.ptr<4>"), as_ir_value(fx.Int64(addr))).result
    v = Vec(_llvm.LoadOp(T.vec(4, T.f32), p, alignment=16, invariant=True).result)
    return [fx.Float32(v[i]) for i in range(4)]


def compile_mhc_seam_coalesced(ks, waves, has_post, quant, mean, repeat):
    bm = 16
    cw = H // ks
    assert H % ks == 0 and cw % 256 == 0 and bm % waves == 0 and waves >= 4
    rpi = 2 if cw == 256 else 1  # rows a wave instruction (512 columns of one row, or 256 of two: lanes 0-31 / 32-63)
    ipr = max(1, cw // 512)  # wave instructions a row (group)
    rw = bm // waves  # rows a wave
    assert rw % rpi == 0 and rpi <= 2
    npairs = NS * (cw // 32)  # (stream, 32-column chunk) projection pairs of the split
    assert npairs % waves == 0
    ppw = npairs // waves
    cwp = cw + 8  # padded LDS tile row (bf16)
    tile_dw = NS * bm * cwp // 2
    red_dw = waves * bm * PSLOT
    buf_dw = max(tile_dw, red_dw)
    nthr = 64 * waves
    ci = 16 + bm
    assert 4 * (buf_dw + 2 * bm + bm * PSLOT + bm + 4) <= 160 * 1024, "LDS"
    name = (f"mhc_seam_coalesced_h5120_ks{ks}_w{waves}" + ("" if has_post else "_nopost") + ("_mx" if quant else "")
            + ("_mean" if mean else ""))

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Int32, buf_dw]  # the new residual tile, then the waves' projection partials
        sqr: fx.Array[fx.Float32, bm]
        sqx: fx.Array[fx.Float32, bm]
        fin: fx.Array[fx.Float32, bm * PSLOT]
        rst: fx.Array[fx.Float32, bm]
        flag: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[nthr, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_rms_eps: fx.Int32,
        i32_pre_eps: fx.Int32,
        i32_sk_eps: fx.Int32,
        i32_post_mult: fx.Int32,
        i32_norm_eps: fx.Int32,
        arg_res: fx.Int64,  # [m, 4, H] bf16
        arg_fn: fx.Int64,  # packed B operands
        arg_y: fx.Int64,  # [m, H] bf16
        arg_pm: fx.Int64,  # [m, 4] f32
        arg_cm: fx.Int64,  # [m, 4, 4] f32
        arg_pre: fx.Int64,  # [m, 4] f32
        arg_scale: fx.Int64,  # [3] f32
        arg_base: fx.Int64,  # [24] f32
        arg_nw: fx.Int64,  # [H] bf16
        arg_rout: fx.Int64,  # [m, 4, H] bf16
        arg_post: fx.Int64,  # [m, 4] f32
        arg_comb: fx.Int64,  # [m, 16] f32
        arg_npre: fx.Int64,  # [m, 4] f32
        arg_out: fx.Int64,  # [m, H] bf16
        arg_codes: fx.Int64,  # [m, H] e4m3
        arg_qs: fx.Int64,  # [m, H / 32] u8
        arg_mean: fx.Int64,  # [m, H] bf16
        arg_part: fx.Int64,  # [blocks, bm, ks, 32] f32
        arg_ctrl: fx.Int64,  # [blocks, ci] i32
    ):
        tx = fx.thread_idx.x
        bid = fx.block_idx.x
        q8 = bid // 8
        blk = (q8 // ks) * 8 + bid % 8
        split = q8 % ks
        nblk = (i32_m + bm - 1) // bm
        if blk < nblk:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            smem = fx.SharedAllocator().allocate(Shared).peek()
            buf, sqr_l, sqx_l, fin, rst, flag = (smem.buf.ptr, smem.sqr.ptr, smem.sqx.ptr, smem.fin.ptr, smem.rst.ptr,
                                                 smem.flag.ptr)
            bbase = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptrtoint(smem.buf.ptr))))
            m64 = fx.Int64(i32_m)

            def rsrc(addr, nbytes):
                return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

            def ldf(r, off, n):
                v = buffer_ops.buffer_load(r, off, vec_width=n, dtype=fx.Float32)
                return Vec(v) if n > 1 else fx.Float32(v)

            rr = rsrc(arg_res, m64 * (NS * H * 2))
            ror = rsrc(arg_rout, m64 * (NS * H * 2))
            if fx.const_expr(has_post):
                yr = rsrc(arg_y, m64 * (H * 2))
            fr = rsrc(arg_fn, NS * CHUNKS * 3 * 1024)
            nwr = rsrc(arg_nw, H * 2)
            outr = rsrc(arg_out, m64 * (H * 2))
            if fx.const_expr(quant):
                cdr = rsrc(arg_codes, m64 * H)
                qsr = rsrc(arg_qs, m64 * (H // 32))
            if fx.const_expr(mean):
                mnr = rsrc(arg_mean, m64 * (H * 2))
            col0 = split * cw

            def tile_addr(s, r, col):  # bytes
                return bbase + ((s * bm + r) * cwp + col) * 2

            def fn_ops(pi):
                """The fn B operands (hi / lo of mixes 0-15, hi | lo of 16-23) of the wave's pair pi."""
                p = wave * ppw + pi
                s = p // (cw // 32)
                cg = col0 // 32 + p % (cw // 32)
                return [Vec(buffer_ops.buffer_load(fr, ((s * CHUNKS + cg) * 3 + o) * 256 + lane * 4, vec_width=4,
                                                   dtype=fx.Int32)) for o in range_constexpr(3)]

            # ---- the wave's rows: post-mix, tile, collapse, square sums
            rsub = lane // 32 if fx.const_expr(rpi == 2) else fx.Int32(0)
            lcol = (lane % 32) * 8 if fx.const_expr(rpi == 2) else lane * 8  # the lane's first column in its segment
            keep = []  # per (row group, q): (packed R' of the streams, packed x1)

            def load_row(i, q):
                rowg = blk * bm + wave * rw + i * rpi + rsub
                cdw = (col0 + q * 512 + lcol) // 2
                rs = [Vec(buffer_ops.buffer_load(rr, rowg * (NS * ROW_DW) + s * ROW_DW + cdw, vec_width=4,
                                                 dtype=fx.Int32)) for s in range_constexpr(NS)]
                if fx.const_expr(not has_post):
                    return rs, None
                return rs, Vec(buffer_ops.buffer_load(yr, rowg * ROW_DW + cdw, vec_width=4, dtype=fx.Int32))

            def row_mixes(i):
                """(post [4], comb [4][4], pre [4]) of the row group i, in SGPRs."""
                r0 = fx.Int32(blk * bm + wave * rw + i * rpi)

                def sl(rg):
                    rg64 = fx.Int64((rg < i32_m).select(rg, i32_m - 1))  # padding rows read row m - 1, unused
                    pre = _sload4(arg_pre + rg64 * 16)
                    if fx.const_expr(not has_post):
                        return None, None, pre
                    return _sload4(arg_pm + rg64 * 16), [_sload4(arg_cm + rg64 * 64 + 16 * h)
                                                         for h in range_constexpr(NS)], pre

                g0 = sl(r0)
                if fx.const_expr(rpi == 1):
                    return g0
                g1 = sl(r0 + 1)  # lanes 32-63 own the group's second row
                hi = lane >= 32
                pick = lambda a, b: [hi.select(y, x) for x, y in zip(a, b)]  # noqa: E731
                if fx.const_expr(not has_post):
                    return None, None, pick(g0[2], g1[2])
                return pick(g0[0], g1[0]), [pick(a, b) for a, b in zip(g0[1], g1[1])], pick(g0[2], g1[2])

            mixes = [row_mixes(i) for i in range_constexpr(rw // rpi)]
            means = []  # (packed mean, dword offset): stored after the barrier
            for i in range_constexpr(rw // rpi):
                r = wave * rw + i * rpi + rsub
                rowg = blk * bm + r
                pv, cv, qv = mixes[i]
                sr_acc = fx.Float32(0.0)
                sx_acc = fx.Float32(0.0)
                for q in range_constexpr(ipr):
                    cdw = (col0 + q * 512 + lcol) // 2  # dword offset of the lane's 8 columns
                    rs, yraw = load_row(i, q)
                    pk = []
                    if fx.const_expr(has_post):
                        yv = _unpack8(yraw)
                        f = [_unpack8(x) for x in rs]
                    for j in range_constexpr(NS):
                        if fx.const_expr(has_post):
                            vals = []
                            for e in range_constexpr(8):
                                a = pv[j] * yv[e]
                                for h in range_constexpr(NS):
                                    a = fx.math.fma(cv[h][j], f[h][e], a)
                                vals.append(a)
                            pk.append(_pack8(vals))
                        else:
                            pk.append([fx.Int32(rs[j][k]) for k in range_constexpr(4)])
                        _llvm.StoreOp(fx.as_ir_value(Vec.from_elements(pk[j], fx.Int32)),
                                      _lds_ptr(tile_addr(j, r, q * 512 + lcol)), alignment=16)
                    gf = [_unpack8(p) for p in pk]
                    for s in range_constexpr(NS):
                        for e in range_constexpr(8):
                            sr_acc = fx.math.fma(gf[s][e], gf[s][e], sr_acc)
                    if fx.const_expr(mean):
                        mv = [((gf[0][e] + gf[1][e]) + gf[2][e] + gf[3][e]) * fx.Float32(0.25)
                              for e in range_constexpr(8)]
                        means.append((_pack8(mv), rowg * ROW_DW + cdw))
                    x1v = []
                    for e in range_constexpr(8):
                        a = qv[0] * gf[0][e]
                        for s in range_constexpr(1, NS):
                            a = fx.math.fma(qv[s], gf[s][e], a)
                        x1v.append(a)
                    x1p = _pack8(x1v)
                    x1f = _unpack8(x1p)
                    for e in range_constexpr(8):
                        sx_acc = fx.math.fma(x1f[e], x1f[e], sx_acc)
                    keep.append((pk, x1p))
                if fx.const_expr(rpi == 2):
                    sr_w = _half_sum_lane31_63(sr_acc)
                    sx_w = _half_sum_lane31_63(sx_acc)
                    if lane % 32 == 31:
                        _put(sqr_l, r, sr_w)
                        _put(sqx_l, r, sx_w)
                else:
                    sr_w = _wave_sum_lane63(sr_acc)
                    sx_w = _wave_sum_lane63(sx_acc)
                    if lane == 63:
                        _put(sqr_l, r, sr_w)
                        _put(sqx_l, r, sx_w)
            gpu.barrier()
            # stored here: a VMEM store among the rows' square-sum reductions makes that sum nondeterministic (measured)
            for mv, off in means:
                buffer_ops.buffer_store(Vec.from_elements(mv, fx.Int32), mnr, off)

            # ---- projection partials, A from the tile
            row16 = lane % 16
            kq = lane // 16
            acc12 = Vec.filled(4, 0.0, fx.Float32)
            acc3 = Vec.filled(4, 0.0, fx.Float32)
            for pi in range_constexpr(ppw):
                p = wave * ppw + pi
                s = p // (cw // 32)
                c = p % (cw // 32)
                bo = fn_ops(pi)
                a4 = Vec(_llvm.LoadOp(T.vec(4, T.i32), _lds_ptr(tile_addr(s, row16, c * 32 + kq * 8)),
                                      alignment=16).result)
                acc12 = _mfma(a4, bo[0], acc12)
                acc12 = _mfma(a4, bo[1], acc12)
                acc3 = _mfma(a4, bo[2], acc3)
            gpu.barrier()  # the tile is read: its LDS now takes the waves' partials
            for e in range_constexpr(4):
                _put(buf, (wave * bm + 4 * kq + e) * PSLOT + row16, fx.Float32(acc12[e]).bitcast(fx.Int32))
                _put(buf, (wave * bm + 4 * kq + e) * PSLOT + 16 + row16, fx.Float32(acc3[e]).bitcast(fx.Int32))
            gpu.barrier()

            def mix_value(o):
                """Output o = row * 32 + slot of the split's partial row (slots 0-23 mixes, 24-25 square sums)."""
                ro, slot = o // PSLOT, o % PSLOT
                comb = (slot >= 16) & (slot < 24)
                lo = (slot < 24).select(slot, fx.Int32(0))
                hi = comb.select(slot + 8, fx.Int32(0))
                v = fx.Float32(0.0)
                for w in range_constexpr(waves):
                    a = fx.Int32(buf[(w * bm + ro) * PSLOT + lo]).bitcast(fx.Float32)
                    b = fx.Int32(buf[(w * bm + ro) * PSLOT + hi]).bitcast(fx.Float32)
                    v = v + a + comb.select(b, fx.Float32(0.0))
                return (slot == 24).select(sqr_l[ro], (slot == 25).select(sqx_l[ro],
                                                                          (slot < 24).select(v, fx.Float32(0.0))))

            part_r = rsrc(arg_part, fx.Int64(nblk) * (bm * ks * PSLOT * 4))
            ctrl_r = rsrc(arg_ctrl, fx.Int64(nblk) * (ci * 4))
            ctrl_ptr_ty = fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4)

            def word_ptr(slot):
                return fx.inttoptr(ctrl_ptr_ty, arg_ctrl + fx.Int64(blk) * (ci * 4) + slot * 4)

            def fence(ordering):
                fx.llvm.memory_fence(syncscope=rocdl.SyncScope.Workgroup, ordering=ordering)

            for it in range_constexpr(-(-bm * PSLOT // nthr)):
                o = it * nthr + tx
                if o < bm * PSLOT:
                    buffer_ops.buffer_store(mix_value(o), part_r,
                                            ((blk * bm + o // PSLOT) * ks + split) * PSLOT + o % PSLOT)
            rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if tx == 0:
                fence(fx.AtomicOrdering.Release)
                old = fx.llvm.atomic_add(word_ptr(0), fx.Int32(1), syncscope=rocdl.SyncScope.Agent,
                                         ordering=fx.AtomicOrdering.Monotonic)
                if (old & 255) == ks - 1:  # all arrived: re-arm (generation + 1, arrivals 0), releasing the others
                    fx.llvm.atomic_add(word_ptr(0), fx.Int32(256 - ks), syncscope=rocdl.SyncScope.Agent,
                                       ordering=fx.AtomicOrdering.Monotonic)
                _put(flag, 0, old)
            gpu.barrier()
            old_w = flag[0]

            # the new residual after the arrival: its stores do not delay the hand-off
            for i in range_constexpr(rw // rpi if has_post else 0):
                rowg = blk * bm + wave * rw + i * rpi + rsub
                for q in range_constexpr(ipr):
                    cdw = (col0 + q * 512 + lcol) // 2
                    pk = keep[i * ipr + q][0]
                    for j in range_constexpr(NS):
                        buffer_ops.buffer_store(Vec.from_elements(pk[j], fx.Int32), ror,
                                                rowg * (NS * ROW_DW) + j * ROW_DW + cdw)

            if (old_w & 255) != ks - 1:
                if tx == 0:
                    sp = word_ptr(0)
                    cur = fx.generic_load(sp, dtype=fx.Int32, memory_order=fx.AtomicOrdering.Monotonic,
                                          syncscope=rocdl.SyncScope.Agent)
                    while (cur >> 8) == (old_w >> 8):
                        rocdl.s_sleep(1)
                        cur = fx.generic_load(sp, dtype=fx.Int32, memory_order=fx.AtomicOrdering.Monotonic,
                                              syncscope=rocdl.SyncScope.Agent)
                gpu.barrier()
            fence(fx.AtomicOrdering.Acquire)
            nrm_eps_v = i32_norm_eps.bitcast(fx.Float32)
            for it in range_constexpr(-(-bm // nthr)):
                r_i = it * nthr + tx
                if r_i < bm:
                    v = fx.Float32(0.0)
                    for k in range_constexpr(ks):  # sum x1^2 in split order
                        v = v + fx.Float32(buffer_ops.buffer_load(part_r, ((blk * bm + r_i) * ks + k) * PSLOT + 25,
                                                                  vec_width=1, dtype=fx.Float32,
                                                                  cache_modifier=CM_L1_BYPASS))
                    _put(rst, r_i, _rsq(v * fx.Float32(1.0 / H) + nrm_eps_v))
            if (old_w & 255) == ks - 1:
                # the last arrival also finishes the block's gates
                for it in range_constexpr(-(-bm * PSLOT // nthr)):
                    o = it * nthr + tx
                    if o < bm * PSLOT:
                        base_idx = ((blk * bm + o // PSLOT) * ks) * PSLOT + o % PSLOT
                        v = fx.Float32(0.0)
                        for k in range_constexpr(ks):
                            v = v + fx.Float32(buffer_ops.buffer_load(part_r, base_idx + k * PSLOT, vec_width=1,
                                                                      dtype=fx.Float32, cache_modifier=CM_L1_BYPASS))
                        _put(fin, o, v)
            gpu.barrier()

            # ---- normalize the wave's rows (+ MXFP8)
            for i in range_constexpr(rw // rpi):
                r = wave * rw + i * rpi + rsub
                rowg = blk * bm + r
                rs_v = rst[r]
                for q in range_constexpr(ipr):
                    cdw = (col0 + q * 512 + lcol) // 2
                    x1f = _unpack8(keep[i * ipr + q][1])
                    wf = _unpack8(Vec(buffer_ops.buffer_load(nwr, cdw, vec_width=4, dtype=fx.Int32)))
                    yp = _pack8([(x1f[e] * rs_v) * wf[e] for e in range_constexpr(8)])
                    buffer_ops.buffer_store(Vec.from_elements(yp, fx.Int32), outr, rowg * ROW_DW + cdw)
                    if fx.const_expr(quant):
                        yb = _unpack8(yp)
                        ex, rescale = _e8m0_quad(yb)
                        cd = _codes(yb, rescale)
                        cbyte = col0 + q * 512 + lcol
                        buffer_ops.buffer_store(Vec.from_elements(cd, fx.Int32), cdr, rowg * (H // 4) + cbyte // 4)
                        buffer_ops.buffer_store(ex.to(fx.Int8), qsr, rowg * (H // 32) + cbyte // 32,
                                                mask=(lane % 4) == 0, offset_is_bytes=True)

            if (old_w & 255) == ks - 1:
                s0 = ldf(rsrc(arg_scale, 12), 0, 1)
                s1 = ldf(rsrc(arg_scale, 12), 1, 1)
                s2 = ldf(rsrc(arg_scale, 12), 2, 1)
                br = rsrc(arg_base, 96)
                rms_eps = i32_rms_eps.bitcast(fx.Float32)
                sk_eps = i32_sk_eps.bitcast(fx.Float32)
                pre_eps = i32_pre_eps.bitcast(fx.Float32)
                post_mult = i32_post_mult.bitcast(fx.Float32)
                for pg in range_constexpr(-(-(bm // 4) // waves)):
                    rg = wave + waves * pg
                    if rg < bm // 4:
                        lr = rg * 4 + lane // 16
                        e = lane % 16
                        rgl = blk * bm + lr
                        rsg = _rsq(fin[lr * PSLOT + 24] * fx.Float32(1.0 / (NS * H)) + rms_eps)
                        a = fin[lr * PSLOT + 8 + e] * rsg * s2 + ldf(br, 8 + e, 1)
                        mx = _maxnum(a, _dpp_f(a, DPP_QUAD_SWAP1))
                        mx = _maxnum(mx, _dpp_f(mx, DPP_QUAD_SWAP2))
                        ex2 = _exp2((a - mx) * fx.Float32(LOG2E))
                        sm = ex2 + _dpp_f(ex2, DPP_QUAD_SWAP1)
                        sm = sm + _dpp_f(sm, DPP_QUAD_SWAP2)
                        pm = ex2 * _rcp(sm) + sk_eps
                        cs = pm + _dpp_f(pm, DPP_ROW_ROR4)
                        cs = cs + _dpp_f(cs, DPP_ROW_ROR8)
                        pm = pm * _rcp(cs + sk_eps)
                        for _ in range_constexpr(repeat - 1):
                            sm = pm + _dpp_f(pm, DPP_QUAD_SWAP1)
                            sm = sm + _dpp_f(sm, DPP_QUAD_SWAP2)
                            pm = pm * _rcp(sm + sk_eps)
                            cs = pm + _dpp_f(pm, DPP_ROW_ROR4)
                            cs = cs + _dpp_f(cs, DPP_ROW_ROR8)
                            pm = pm * _rcp(cs + sk_eps)
                        buffer_ops.buffer_store(pm, rsrc(arg_comb, m64 * 64), rgl * 16 + e)
                        ep = e % 8
                        v = fin[lr * PSLOT + ep] * rsg * (e < 4).select(s0, s1) + ldf(br, ep, 1)
                        sg = _rcp(fx.Float32(1.0) + _exp2(v * fx.Float32(-LOG2E)))
                        buffer_ops.buffer_store(sg + pre_eps, rsrc(arg_npre, m64 * 16), rgl * 4 + e, mask=e < 4)
                        buffer_ops.buffer_store(sg * post_mult, rsrc(arg_post, m64 * 16), rgl * 4 + e - 4,
                                                mask=(e >= 4) & (e < 8))


    @flyc.jit
    def launch_mhc_seam(
        arg_res: fx.Int64,
        arg_fn: fx.Int64,
        arg_y: fx.Int64,
        arg_pm: fx.Int64,
        arg_cm: fx.Int64,
        arg_pre: fx.Int64,
        arg_scale: fx.Int64,
        arg_base: fx.Int64,
        arg_nw: fx.Int64,
        arg_rout: fx.Int64,
        arg_post: fx.Int64,
        arg_comb: fx.Int64,
        arg_npre: fx.Int64,
        arg_out: fx.Int64,
        arg_codes: fx.Int64,
        arg_qs: fx.Int64,
        arg_mean: fx.Int64,
        arg_part: fx.Int64,
        arg_ctrl: fx.Int64,
        i32_m: fx.Int32,
        i32_rms_eps: fx.Int32,
        i32_pre_eps: fx.Int32,
        i32_sk_eps: fx.Int32,
        i32_post_mult: fx.Int32,
        i32_norm_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            i32_m, i32_rms_eps, i32_pre_eps, i32_sk_eps, i32_post_mult, i32_norm_eps, arg_res, arg_fn, arg_y,
            arg_pm, arg_cm, arg_pre, arg_scale, arg_base, arg_nw, arg_rout, arg_post, arg_comb, arg_npre, arg_out,
            arg_codes, arg_qs, arg_mean, arg_part, arg_ctrl,
        ).launch(grid=(fx.Int64(((i32_m + 8 * bm - 1) // (8 * bm)) * 8 * ks), 1, 1), block=(nthr, 1, 1), stream=stream)

    launch_mhc_seam.kernel_name = name
    launch_mhc_seam.compile_hints = dict(PRELOAD_HINTS)
    return launch_mhc_seam
