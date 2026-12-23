# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sparse MLA decode attention over per-tensor e4m3 KV rows, head-group variant: a workgroup is a (query row, group of
``hg`` heads) unit, ``hg`` = 16, 32 or 64. GLM-5.4 shape: 64 heads, latent 512 + RoPE 64, top-2048 prefix plus a
128-key causal window (up to ``MAXK`` keys per row, both lists as one ragged key set), bf16 latent output.

Adapted from ``sparse_mla_decode_fp8kv_h64_d512_rot64/kernel_hg.py`` (same project; attribution in the header of
that package). The head groups of a row land on one XCD (the L2 serves the key rows to all of them) and run
concurrently, so a row of few tokens spreads over ``64 / hg`` CUs and needs no split-KV combine. The key loop, the
3-slot DMA ring of 64-key tiles (``global_load_async_lds``), the swizzle and the P / stats hand-off between the QK
waves and the PV waves are those of the source kernel. Differences for this shape:

- A KV row is 576 e4m3 bytes: a 512-byte latent (also V) and 64 RoPE bytes. The latent is staged in the ring's
  ``kv`` area (512-byte rows, 16-byte pieces XOR-swizzled by ``swz``); the RoPE tail is staged in ``rope`` (64-byte
  rows, 4 pieces XOR-swizzled by row bits) and QK runs a 5th 128-dim MFMA step whose inactive 64 dims are zero.
- QK is ``v_mfma_scale_f32_16x16x128_f8f6f4`` on S^T = K Q^T: lane (head n, quad q) gets the 4 keys 4 q + r of a
  16-key block, so a lane's softmax state is 4 keys of one head and the row sums stay per lane until the epilogue. 4
  QK waves: 2 key halves (the PV E8M0 scale is per 32 keys) x 2 head slots of 16 heads (hg = 16: one slot; hg = 64:
  2 blocks of 16 heads per wave).
- PV is ``v_mfma_scale_f32_32x32x64_f8f6f4`` on O^T = V^T P^T with P as e4m3 hi + residual terms: 4 waves (dims 128 g
  .. + 127 of the 32 heads), 8 for hg = 64 (2 head tiles x 4 dim groups); hg = 16 puts the residual term in the MFMA
  columns 16..31 and the epilogue adds the two halves. The first reference of the lazy softmax is SLACK above the
  tile's max, so a later tile that does not exceed it by 2^SLACK skips the recompute and the O rescale.
- A tile whose exponent is more than ``EMAX`` above the reference (scores of hundreds of log2 units: the MX scale and
  the fp32 accumulator cannot carry the jump) restarts the accumulator at that exponent: the QK waves write each
  block's exponent excess ``x`` and ``alpha`` (one ulp below 1 when the block's own exponent is above the reference,
  0 when the reference moved by more than ``EMAX``) into ``pr``, the PV waves take their slow path when
  ``alpha < 1``, decide the restart from both blocks' ``x`` and zero the old sum. The sum ``L`` is relative to its own
  block's reference.
- The epilogue rounds O / sum to bf16 and stores the 512 latent dims straight to the global output; the attention sink
  (if any) is a key without a value and rows without keys store zeros.
- hg = 64 is persistent: a workgroup runs its units (rows ``j + k wgs`` of its XCD's chunk) one after the other, the
  ids list is double buffered in LDS, and the next unit's first tiles load right after the last tile's barrier while
  the epilogue runs. The next unit's indptr entries pass in ``rec`` (LDS).
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .kernel import (
    BN, D, DK, EMAX, H, LAZY, LOG2E, MAXK, PPITCH, PQ, PRELOAD_HINTS, ROPE, STAGES, TILE_B,
    _aadd, _afma, _amul, _as_f32, _asub_t, _barrier, _bits, _cat8, _exp2, _g_ptr, _ld128, _ld_f32, _ld_inv_f32,
    _ld_inv_i32, _lds_ptr, _maxf_nn, _mfma16, _mfma32s, _pack4_fp8, _permlane_swap, _pk_bf16, _raw, _st64,
    _st_f32, _tr8, _unpack2_fp8, _waitcnt_vm, _xlane4, swz,
)  # fmt: skip

HEAD_GROUPS = (16, 32, 64)
SLACK = 3.0  # log2 headroom of the first reference: later tiles rarely exceed it


def rswz(row):
    """The 16-byte piece index of a 64-byte RoPE row is XORed with this (row bits 1 and 3)."""
    return ((row >> 1) & 1) | (((row >> 3) & 1) << 1)


def _dma16(src, dst):
    _rocdl_ods.global_load_async_lds(src, dst, 16, 0, aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0))


def compile_sparse_mla_decode_hg(
    hg: int = 16, p_terms: int = 2, has_extra: bool = True, splitk: bool = False
):
    """``hg``: heads per workgroup. ``p_terms``: 2 = P as hi + residual e4m3, 1 = one e4m3 P."""
    assert hg in HEAD_GROUPS and p_terms in (1, 2) and not (splitk and hg == 64)
    NS = STAGES
    HG = hg
    PERSIST = hg == 64  # units of a workgroup overlap: the next unit's first tiles load during this unit's epilogue
    NHGU = H // HG  # workgroups per row
    HBW = 2 if HG == 64 else 1  # 16-head blocks per QK wave
    HSLOT = 2  # QK wave slots per key half
    NHGW = 1 if HG == 16 else 2  # of them used
    NQW = 2 * HSLOT  # QK waves
    NPW = 8 if HG == 64 else 4  # PV waves
    NWV = NQW + NPW
    COLTERM = HG == 16 and p_terms == 2
    PV_TERMS = 1 if COLTERM else p_terms
    P_ROWS = p_terms * HG if HG >= 32 else 32
    P_BUF = P_ROWS * PPITCH
    ROWS_W = 64 // NPW  # key rows of a tile one PV wave loads
    DMA_PER_WAVE = ROWS_W // 2  # 1 KB latent DMA instructions per PV wave and tile
    DMA_N = DMA_PER_WAVE + 1  # plus the wave's RoPE DMA
    ROPE_TB = ROWS_W * ROPE
    ROPE_STAGE_B = BN * ROPE if ROPE_TB >= 1024 else BN * ROPE + (1024 - ROPE_TB)
    name = (
        f"sparse_mla_decode_hg{HG}_p{p_terms}"
        + ("_x" if has_extra else "")
        + ("_sk" if splitk else "")
    )

    @fx.struct
    class Shared:
        kv: fx.Array[fx.Uint8, NS * TILE_B, 16]
        rope: fx.Array[fx.Uint8, NS * ROPE_STAGE_B, 16]
        p: fx.Array[fx.Uint8, 2 * P_BUF, 16]
        mu: fx.Array[fx.Float32, 2 * 2 * H]
        pr: fx.Array[fx.Int32, 2 * H * 4]
        fin: fx.Array[fx.Float32, 3 * H]
        ids: fx.Array[fx.Int32, 2 * MAXK]
        rec: fx.Array[fx.Int32, 8]

    @flyc.kernel(name=name, known_block_size=[64 * NWV, 1, 1])
    def kernel(
        arg_q: fx.Int64,
        arg_main: fx.Int64,
        arg_xtra: fx.Int64,
        arg_mip: fx.Int64,
        arg_mid: fx.Int64,
        arg_xip: fx.Int64,
        arg_xid: fx.Int64,
        arg_sink: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_ml: fx.Int64,
        arg_qs: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_units_x: fx.Int32,
        i32_wgs_x: fx.Int32,
        i32_S: fx.Int32,
        i32_m_lg: fx.Int32,
        i32_m_st: fx.Int32,
        i32_x_lg: fx.Int32,
        i32_x_st: fx.Int32,
        f32_sm: fx.Float32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx0 = fx.thread_idx.x
        tx = tx0
        bx = fx.block_idx.x
        lane = tx % 64
        w8 = fx.Int32(_rocdl.readfirstlane(T.i32, tx // 64))
        isq = w8 < NQW
        l32, hh = lane % 32, lane // 32
        i16, q4 = lane % 16, lane // 16
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        zero16 = Vec.filled(16, 0.0, fx.Float32)

        xcd = bx % 8
        jx = bx // 8

        lds_kv = fx.Int32(fx.ptrtoint(smem.kv.ptr))
        lds_rope = fx.Int32(fx.ptrtoint(smem.rope.ptr))
        lds_p = fx.Int32(fx.ptrtoint(smem.p.ptr))
        lds_mu = fx.Int32(fx.ptrtoint(smem.mu.ptr))
        lds_pr = fx.Int32(fx.ptrtoint(smem.pr.ptr))
        lds_fin = fx.Int32(fx.ptrtoint(smem.fin.ptr))
        lds_ids = fx.Int32(fx.ptrtoint(smem.ids.ptr))
        lds_rec = fx.Int32(fx.ptrtoint(smem.rec.ptr))

        def uni(v):
            return fx.Int32(_rocdl.readfirstlane(T.i32, v))

        qs = _ld_inv_f32(arg_qs)
        ks = _ld_inv_f32(arg_ks)
        c_sc = f32_sm * qs * ks
        nu = (i32_units_x - jx + i32_wgs_x - 1) // i32_wgs_x
        nu = (jx < i32_units_x).select(nu, fx.Int32(0))
        for unit_i in range(fx.Index(0), fx.Index(nu), fx.Index(1)):  # type: ignore[call-overload]
            # lane-derived values are recomputed per unit: the compiler would hoist them out of this loop and keep them
            # live through the key loops
            z = fx.Int32(_llvm.inline_asm(T.i32, [], "s_mov_b32 $0, 0", "=s", has_side_effects=True))
            tx = tx0 + z
            lane = tx % 64
            l32, hh = lane % 32, lane // 32
            i16, q4 = lane % 16, lane // 16

            def unit_geom(idx):
                geom = SimpleNamespace()
                loc = jx + fx.Int32(idx) * i32_wgs_x
                geom.unit = xcd * i32_units_x + loc
                row = geom.unit // (NHGU * i32_S)
                geom.split = geom.unit % i32_S
                geom.head_base = ((geom.unit // i32_S) % NHGU) * HG
                geom.live = (loc < i32_units_x) & (row < i32_T)
                geom.rowc = geom.live.select(row, fx.Int32(0))
                return geom

            def unit_ptrs(geom):
                """(first main index, main keys, first extra index, extra keys) of the unit's row."""
                ms = uni(_ld_inv_i32(arg_mip + fx.Int64(geom.rowc) * 4))
                n_main = uni(_ld_inv_i32(arg_mip + fx.Int64(geom.rowc) * 4 + 4)) - ms
                if const_expr(has_extra):
                    xs = uni(_ld_inv_i32(arg_xip + fx.Int64(geom.rowc) * 4))
                    n_x = uni(_ld_inv_i32(arg_xip + fx.Int64(geom.rowc) * 4 + 4)) - xs
                else:
                    xs = fx.Int32(0)
                    n_x = fx.Int32(0)
                return [ms, n_main, xs, n_x]

            def unit_ptrs_raw(geom):
                """The row's indptr entries as vector loads (not waited for by the barriers; ``unit_ptrs_fin`` uses them)."""
                zero = fx.Int32(0)

                def ld(base):
                    return fx.Int32(_llvm.load(T.i32, _g_ptr(base + fx.Int64(geom.rowc) * 4), alignment=4))

                return [ld(arg_mip), ld(arg_mip + 4), ld(arg_xip) if has_extra else zero, ld(arg_xip + 4) if has_extra else zero]

            def unit_ptrs_fin(raw):
                ms = uni(raw[0])
                xs = uni(raw[2])
                return [ms, uni(raw[1]) - ms, xs, uni(raw[3]) - xs]

            def unit_info(geom, ptrs):
                info = SimpleNamespace(**vars(geom))
                info.ms, info.n_main, info.xs, n_x = ptrs
                n_row = info.n_main + n_x
                nt_base = (n_row + (BN - 1)) // BN
                if const_expr(splitk):
                    tps = (nt_base + i32_S - 1) // i32_S
                    t0 = info.split * tps
                    rem_t = nt_base - t0
                    nt_row = (rem_t > 0).select(rem_t, fx.Int32(0))
                    nt_row = (nt_row > tps).select(tps, nt_row)
                    info.nt = info.live.select(nt_row, fx.Int32(0))
                else:
                    t0 = fx.Int32(0)
                    info.nt = info.live.select(nt_base, fx.Int32(0))
                info.t0 = t0
                info.nt_base = info.live.select(nt_base, fx.Int32(0))
                info.n_unit = (info.live & (nt_base > 0)).select(n_row, fx.Int32(0))
                info.kmax = (info.n_unit > 0).select(info.n_unit - 1, fx.Int32(0))
                return info

            def stage_load(info, kps):
                """The slot ids of the list positions ``kps`` (clamped to the unit's last key): global loads."""
                out = []
                for kp in kps:
                    kpg = (kp < info.n_unit).select(kp, info.kmax)
                    if const_expr(has_extra):
                        in_main = kpg < info.n_main
                        sptr = in_main.select(
                            arg_mid + fx.Int64(info.ms + kpg) * 4,
                            arg_xid + fx.Int64(info.xs + kpg - info.n_main) * 4,
                        )
                    else:
                        in_main = kpg >= 0
                        sptr = arg_mid + fx.Int64(info.ms + kpg) * 4
                    out.append(fx.Int32(_llvm.load(T.i32, _g_ptr(sptr), alignment=4)))
                    out.append(in_main.select(fx.Int32(1), fx.Int32(0)))
                return out

            def stage_store(loaded, kps, buf):
                """Cache row index (bit 31: extra cache) of every position into the LDS list ``buf``."""
                for i_, kp in enumerate(kps):
                    kp = (kp > MAXK - 1).select(fx.Int32(MAXK - 1), kp)
                    slot = loaded[2 * i_]
                    in_main = loaded[2 * i_ + 1] != 0
                    if const_expr(has_extra):
                        lg = in_main.select(i32_m_lg, i32_x_lg)
                        st = in_main.select(i32_m_st, i32_x_st)
                    else:
                        lg, st = i32_m_lg, i32_m_st
                    rowi = (slot >> lg) * st + (slot & ((fx.Int32(1) << lg) - 1))
                    if const_expr(PERSIST):
                        word = rowi
                        if const_expr(has_extra):
                            word = rowi | in_main.select(fx.Int32(0), fx.Int32(-2147483648))
                        _llvm.store(_raw(word), _lds_ptr(buf + kp * 4), alignment=4)
                    else:
                        base = in_main.select(fx.Int64(arg_main), fx.Int64(arg_xtra)) if has_extra else fx.Int64(arg_main)
                        _llvm.store(_raw(base + fx.Int64(rowi) * DK), _lds_ptr(buf + kp * 8), alignment=8)

            geom = unit_geom(unit_i)
            warm = fx.Int32(0) > fx.Int32(1)
            ptrs = [fx.Int32(0) for _ in range_constexpr(4)]
            if const_expr(PERSIST):
                if fx.Int32(unit_i) > 0:
                    warm = uni(_llvm.load(T.i32, _lds_ptr(lds_rec), alignment=4)) != 0
                if warm:
                    ptrs = [uni(_llvm.load(T.i32, _lds_ptr(lds_rec + 4 * (i_ + 1)), alignment=4)) for i_ in range_constexpr(4)]
                else:
                    ptrs = unit_ptrs(geom)
            else:
                ptrs = unit_ptrs(geom)
            info = unit_info(geom, ptrs)
            live, rowc, head_base, nt, n_unit, split = info.live, info.rowc, info.head_base, info.nt, info.n_unit, info.split
            ids_cur = lds_ids + ((fx.Int32(unit_i) % 2) * (MAXK * 4) if PERSIST else fx.Int32(0))
            ids_nxt = lds_ids + ((fx.Int32(unit_i) + 1) % 2) * (MAXK * 4)
            kps_all = [tx + 64 * NWV * k for k in range_constexpr((MAXK + 64 * NWV - 1) // (64 * NWV))]
            if const_expr(PERSIST):
                if not warm:
                    stage_store(stage_load(info, kps_all), kps_all, ids_cur)
            else:
                stage_store(stage_load(info, kps_all), kps_all, ids_cur)

            # ---------------- QK waves: head block 16 hgw, keys 32 kg .. + 31 of every tile ----------------
            Q = SimpleNamespace()

            def setup_qk():
                hgw, Q.kg = w8 % HSLOT, w8 // HSLOT
                Q.on = hgw < NHGW
                rowk = [32 * Q.kg + 16 * kb + i16 for kb in range_constexpr(2)]
                Q.koff = [
                    [rowk[kb] * D + (((2 * q4 + hf) ^ swz(rowk[kb])) * 16) for hf in range_constexpr(2)]
                    for kb in range_constexpr(2)
                ]
                Q.head = [16 * (HBW * hgw + hb) + i16 for hb in range_constexpr(HBW)]
                Q.pw = [
                    [
                        [
                            (term * HG + Q.head[hb]) * PPITCH + 32 * Q.kg + 16 * kb + 4 * q4
                            for term in range_constexpr(p_terms)
                        ]
                        for kb in range_constexpr(2)
                    ]
                    for hb in range_constexpr(HBW)
                ]

            def qk(slot, qfrag):
                base = lds_kv + slot * TILE_B
                rbase = lds_rope + slot * ROPE_STAGE_B

                def kfrag(s):
                    if s < 4:
                        return [
                            _cat8(_ld128(base + Q.koff[kb][0] + 128 * s), _ld128(base + Q.koff[kb][1] + 128 * s))
                            for kb in range_constexpr(2)
                        ]
                    out = []
                    ok = q4 < 2
                    cq = ok.select(2 * q4, fx.Int32(0))
                    for kb in range_constexpr(2):
                        row = 32 * Q.kg + 16 * kb + i16
                        rw = rswz(row)
                        vals = []
                        for hf in range_constexpr(2):
                            v = _ld128(rbase + row * ROPE + (((cq + hf) ^ rw) * 16))
                            vals += [ok.select(v[k], fx.Int32(0)) for k in range_constexpr(4)]
                        out.append(Vec.from_elements(vals, fx.Int32))
                    return out

                S = [[zero4, zero4] for _ in range_constexpr(HBW)]
                cur = kfrag(0)
                for s in range_constexpr(5):
                    nxt = kfrag(s + 1) if s < 4 else None
                    for kb in range_constexpr(2):
                        for hb in range_constexpr(HBW):
                            S[hb][kb] = _mfma16(cur[kb], qfrag[hb][s], S[hb][kb])
                    cur = nxt
                return S

            def e8m0i(e):
                byte = e + 127
                byte = (byte > 254).select(fx.Int32(254), byte)
                return (byte < 0).select(fx.Int32(0), byte)

            def masked(S, hb, ct):
                sv = [S[hb][kb][r] for kb in range_constexpr(2) for r in range_constexpr(4)]
                if ct == info.nt_base - 1:
                    rem = n_unit - ct * BN - 32 * Q.kg - 4 * q4
                    sv = [
                        (fx.Int32(16 * kb + r) < rem).select(sv[4 * kb + r], neg_inf)
                        for kb in range_constexpr(2)
                        for r in range_constexpr(4)
                    ]
                return sv

            def lmax(sv):
                t4 = [_maxf_nn(sv[2 * i], sv[2 * i + 1]) for i in range_constexpr(4)]
                return _maxf_nn(_maxf_nn(t4[0], t4[1]), _maxf_nn(t4[2], t4[3]))

            def exps(sv, m_use):
                nms = -(m_use > neg_inf).select(m_use - PQ, fx.Float32(0.0))
                return [_exp2(_afma(x, c_sc, nms)) for x in sv]

            def lsum8(ps):
                t4 = [_aadd(ps[i], ps[i + 4]) for i in range_constexpr(4)]
                t2 = [_aadd(t4[0], t4[2]), _aadd(t4[1], t4[3])]
                return _aadd(t2[0], t2[1])

            def write_p(ps, hb, buf):
                pbase = lds_p + buf * P_BUF
                ph = [_pack4_fp8(ps[4 * t], ps[4 * t + 1], ps[4 * t + 2], ps[4 * t + 3]) for t in range_constexpr(2)]
                for t in range_constexpr(2):
                    _llvm.store(_raw(ph[t]), _lds_ptr(pbase + Q.pw[hb][t][0]), alignment=4)
                if const_expr(p_terms == 2):
                    for t in range_constexpr(2):
                        h01 = _unpack2_fp8(ph[t], False)
                        h23 = _unpack2_fp8(ph[t], True)
                        pl = _pack4_fp8(
                            _asub_t(ps[4 * t], h01[0]),
                            _asub_t(ps[4 * t + 1], h01[1]),
                            _asub_t(ps[4 * t + 2], h23[0]),
                            _asub_t(ps[4 * t + 3], h23[1]),
                        )
                        _llvm.store(_raw(pl), _lds_ptr(pbase + Q.pw[hb][t][1]), alignment=4)

            def mu_addr(buf, kgi, hb):
                return lds_mu + (((buf * 2 + kgi) * H + Q.head[hb]) * 4)

            def softmax_first(S, t0):
                """Tile 0: the block's own exponent (max score + SLACK - LAZY, rounded up)."""
                st = []
                for hb in range_constexpr(HBW):
                    sv = masked(S, hb, t0)
                    mx = _xlane4(lmax(sv), _maxf_nn)
                    m_use = fx.math.ceil(mx * c_sc - LAZY + SLACK)
                    ps = exps(sv, m_use)
                    write_p(ps, hb, fx.Int32(0))
                    _st_f32(mu_addr(fx.Int32(0), Q.kg, hb), m_use)
                    st += [neg_inf, m_use, lsum8(ps)]
                return st

            def softmax_next(S, c, ct, buf, state):
                """Tile c >= 1: P relative to the reference of the earlier tiles, recomputed with the block's own exponent
                only where a score exceeds it by more than LAZY."""
                pb = (c - 1) % 2
                svs, Rns, alphas, pss, ovfs = [], [], [], [], []
                for hb in range_constexpr(HBW):
                    R = state[3 * hb]
                    mmax = _maxf_nn(_ld_f32(mu_addr(pb, 0, hb)), _ld_f32(mu_addr(pb, 1, hb)))
                    Rn = (mmax > R).select(mmax, R)
                    alphas.append((mmax - R > EMAX).select(fx.Float32(1.0), _exp2(R - Rn)))
                    sv = masked(S, hb, ct)
                    svs.append(sv)
                    Rns.append(Rn)
                    pss.append(exps(sv, Rn))
                    ovfs.append(lmax(sv) * c_sc > Rn + LAZY)
                ovf_any = ovfs[0] | ovfs[1] if const_expr(HBW == 2) else ovfs[0]
                m_uses = list(Rns)
                Fns = list(Rns)
                xis = [fx.Int32(0) for _ in range_constexpr(HBW)]
                words = [alphas[hb].bitcast(fx.Int32) for hb in range_constexpr(HBW)]
                if fx.Int64(_rocdl.ballot(T.i64, ovf_any)) != fx.Int64(0):
                    m_uses = []
                    pss = []
                    Fns = []
                    xis = []
                    words = []
                    for hb in range_constexpr(HBW):
                        umax = _xlane4(lmax(svs[hb]), _maxf_nn) * c_sc
                        mu_ = (umax > Rns[hb] + LAZY).select(fx.math.ceil(umax - LAZY + SLACK), Rns[hb])
                        m_uses.append(mu_)
                        pss.append(exps(svs[hb], mu_))
                        x = mu_ - Rns[hb]
                        xi = x.to(fx.Int32)
                        xis.append(xi)
                        # the block's own exponent is the new reference of its sum when it is more than EMAX above Rn
                        Fns.append((x > EMAX).select(mu_, Rns[hb]))
                        # a block above the reference sends the PV waves to their slow path through alpha < 1
                        ab = alphas[hb].bitcast(fx.Int32)
                        words.append(ab - ((x > fx.Float32(0.0)) & (ab != 0)).select(fx.Int32(1), fx.Int32(0)))
                out = []
                for hb in range_constexpr(HBW):
                    write_p(pss[hb], hb, buf)
                    _st64(
                        lds_pr + ((buf * H + Q.head[hb]) * 4 + Q.kg * 2) * 4, Vec.from_elements([xis[hb], words[hb]], fx.Int32)
                    )
                    _st_f32(mu_addr(buf, Q.kg, hb), m_uses[hb])
                    L_new = fx.math.fma(
                        lsum8(pss[hb]), _exp2(m_uses[hb] - Fns[hb]), state[3 * hb + 2] * _exp2(state[3 * hb + 1] - Fns[hb])
                    )
                    out += [Rns[hb], Fns[hb], L_new]
                return out

            # ---------------- PV waves: dims 128 dg .. + 127 of the 32 heads of head tile ht0 ----------------
            wp = w8 - NQW
            dg = wp % 4
            ht0 = wp // 4 if NPW == 8 else 0
            Pc = SimpleNamespace()

            def setup_pv():
                vk = (lane % 16) // 2
                vb4 = (lane // 16) % 2
                fv = (vk & 3) | ((((vk >> 2) ^ hh) & 1) << 2)
                Pc.voff = [
                    (16 * hh + vk) * D + ((8 * dg + ((2 * d + vb4) ^ fv)) * 16) + 8 * (lane % 2)
                    for d in range_constexpr(4)
                ]
                Pc.pr_off = [
                    (l32 if HG == 16 else (term * HG + 32 * ht0 + l32)) * PPITCH + 16 * hh
                    for term in range_constexpr(PV_TERMS)
                ]
                Pc.head = (l32 % 16) if HG == 16 else (32 * ht0 + l32)

            dma_off = [((lane % 32) ^ swz(ROWS_W * wp + 2 * jj + hh)) * 16 for jj in range_constexpr(DMA_PER_WAVE)]
            kp_off = [ROWS_W * wp + 2 * jj + hh for jj in range_constexpr(DMA_PER_WAVE)]
            dma_off_all = dma_off + [D + ((lane % 4) ^ rswz(ROWS_W * wp + (lane // 4))) * 16]
            kp_off_all = kp_off + [ROWS_W * wp + (lane // 4)]
            dma_base = [lds_kv] * DMA_PER_WAVE + [lds_rope]
            dma_stride = [TILE_B] * DMA_PER_WAVE + [ROPE_STAGE_B]
            dma_const = [(DMA_PER_WAVE * wp + j) * 1024 for j in range_constexpr(DMA_PER_WAVE)] + [wp * ROWS_W * ROPE]

            def dma_step(c, jj, slot, ids_b=None):
                ids = ids_cur if ids_b is None else ids_b
                kp = c * BN + kp_off_all[jj]
                kp = (kp > MAXK - 1).select(fx.Int32(MAXK - 1), kp)
                if const_expr(PERSIST):
                    w = fx.Int32(_llvm.load(T.i32, _lds_ptr(ids + kp * 4), alignment=4))
                    if const_expr(has_extra):
                        a = (
                            fx.Int64(arg_main)
                            + fx.Int64(w & fx.Int32(0x7FFFFFFF)) * DK
                            + fx.Int64((w >> 31) & fx.Int32(1)) * (fx.Int64(arg_xtra) - fx.Int64(arg_main))
                        )
                    else:
                        a = fx.Int64(arg_main) + fx.Int64(w) * DK
                else:
                    a = fx.Int64(_llvm.load(T.i64, _lds_ptr(ids + kp * 8), alignment=8))
                off = dma_off_all[jj]
                dst = dma_base[jj] + slot * dma_stride[jj] + dma_const[jj]
                _dma16(_g_ptr(a + fx.Int64(off)), _lds_ptr(uni(dst)))

            def wait_dma(later):
                _waitcnt_vm(DMA_N * later)

            def pv_mm(slot, buf, acc, scale, fill):
                base = lds_kv + slot * TILE_B
                pbase = lds_p + buf * P_BUF
                bf = [
                    _cat8(_ld128(pbase + Pc.pr_off[term]), _ld128(pbase + Pc.pr_off[term] + 32))
                    for term in range_constexpr(PV_TERMS)
                ]
                out = []
                for d in range_constexpr(4):
                    parts = []
                    for u in range_constexpr(4):
                        r = _tr8(base + Pc.voff[d] + (u // 2) * 16384 + (u % 2) * 4096)
                        parts += [r[0], r[1]]
                    a8 = Vec.from_elements(parts, fx.Int32)
                    x = acc[d]
                    for term in range_constexpr(PV_TERMS):
                        x = _mfma32s(a8, bf[term], x, scale)
                        if fill is not None:
                            fill()
                    out.append(x)
                return out

            def e8m0(e):
                return e8m0i(e.to(fx.Int32))

            def pv_first(slot, buf, fill=None):
                m0 = _ld_f32(lds_mu + ((buf * 2 + 0) * H + Pc.head) * 4)
                m1 = _ld_f32(lds_mu + ((buf * 2 + 1) * H + Pc.head) * 4)
                e = (hh > 0).select(m1, m0) - _maxf_nn(m0, m1)
                return pv_mm(slot, buf, init_acc, e8m0((e > fx.Float32(-200.0)).select(e, fx.Float32(-200.0))), fill)

            def pv_next(slot, buf, acc, fill=None):
                rec = Vec(_llvm.load(T.vec(4, T.i32), _lds_ptr(lds_pr + ((buf * H + Pc.head) * 4) * 4), alignment=16))
                alpha = fx.arith.minimumf(fx.Int32(rec[1]).bitcast(fx.Float32), fx.Int32(rec[3]).bitcast(fx.Float32))
                scale = fx.Int32(127)
                acc_s = acc
                if fx.Int64(_rocdl.ballot(T.i64, alpha < fx.Float32(1.0))) != fx.Int64(0):
                    # the reference moved or a block's exponent is above it (more than EMAX: the accumulator restarts)
                    x0, x1 = fx.Int32(rec[0]), fx.Int32(rec[2])
                    xm = (x0 > x1).select(x0, x1)
                    x = (hh > 0).select(x1, x0)
                    big = xm > fx.Int32(int(EMAX))
                    scale = e8m0i(big.select(x - xm, x))
                    alpha = big.select(fx.Float32(0.0), alpha)
                    acc_s = [
                        Vec.from_elements([_amul(acc[d][e], alpha) for e in range_constexpr(16)], fx.Float32)
                        for d in range_constexpr(4)
                    ]
                return pv_mm(slot, buf, acc_s, scale, fill)

            def finalize(acc_f, m_f, l_f):
                """O / (sum + sink) of this PV wave's dims as bf16 rows, or the raw accumulator and (m, l) of a split."""
                if const_expr(COLTERM):
                    comb = []
                    for d in range_constexpr(4):
                        el = []
                        for e in range_constexpr(16):
                            a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(acc_f[d][e]), _bits(acc_f[d][e]))
                            el.append(_as_f32(a) + _as_f32(b))
                        comb.append(Vec.from_elements(el, fx.Float32))
                    acc_f = comb
                head = head_base + Pc.head
                if const_expr(splitk):
                    pr = buffer_ops.create_buffer_resource_from_addr(
                        arg_part, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * 8 * D * 4)
                    )
                    mlr = buffer_ops.create_buffer_resource_from_addr(
                        arg_ml, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * 8 * 2 * 4)
                    )
                    for d in range_constexpr(4):
                        x = acc_f[d]
                        for a in range_constexpr(4):
                            dim = 128 * dg + 32 * d + 8 * a + 4 * hh
                            off = ((rowc * H + head) * i32_S + split) * D + dim
                            v = Vec.from_elements([_bits(x[4 * a + r]) for r in range_constexpr(4)], fx.Int32)
                            if const_expr(HG == 16):
                                buffer_ops.buffer_store(v, pr, off, mask=l32 < 16)
                            else:
                                buffer_ops.buffer_store(v, pr, off)
                    moff = ((rowc * H + head) * i32_S + split) * 2
                    mv = Vec.from_elements([_bits(m_f), _bits(l_f)], fx.Int32)
                    if const_expr(HG == 16):
                        buffer_ops.buffer_store(mv, mlr, moff, mask=(l32 < 16) & (hh == 0))
                    else:
                        buffer_ops.buffer_store(mv, mlr, moff, mask=hh == 0)
                else:
                    den = l_f + _exp2(sink2 - m_f + PQ)
                    rv = (l_f > 0).select(ks / den, fx.Float32(0.0))
                    orr = buffer_ops.create_buffer_resource_from_addr(
                        arg_out, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D * 2)
                    )
                    for d in range_constexpr(4):
                        x = acc_f[d]
                        for a in range_constexpr(4):
                            lo = _pk_bf16(x[4 * a] * rv, x[4 * a + 1] * rv)
                            hi = _pk_bf16(x[4 * a + 2] * rv, x[4 * a + 3] * rv)
                            dim = 128 * dg + 32 * d + 8 * a + 4 * hh
                            off = ((rowc * H + head) * D + dim) // 2
                            if const_expr(HG == 16):
                                buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), orr, off, mask=l32 < 16)
                            else:
                                buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), orr, off)

            sink2 = fx.Float32(0.0)
            if not isq:
                sink2 = (
                    fx.Float32(
                        _llvm.load(
                            T.f32,
                            _g_ptr(
                                arg_sink + fx.Int64(head_base + ((l32 % 16) if HG == 16 else (32 * ht0 + l32))) * 4
                            ),
                            alignment=4,
                        )
                    )
                    * LOG2E
                )
            init_acc = [zero16 for _ in range_constexpr(4)]
            m_f = neg_inf
            l_f = fx.Float32(0.0)
            acc_f = init_acc
            if isq:
                setup_qk()
                kps_q = [tx + 64 * NQW * k for k in range_constexpr((MAXK + 64 * NQW - 1) // (64 * NQW))]
                nxt = [fx.Int32(0) for _ in range_constexpr(2 * ((MAXK + 64 * NQW - 1) // (64 * NQW)))]
                has_nq = fx.Int32(0) > fx.Int32(1)
                if const_expr(PERSIST):
                    geom_nq = unit_geom(fx.Int32(unit_i) + 1)
                    raw_nq = unit_ptrs_raw(geom_nq)
                if Q.on:
                    if nt > 0:
                        qr = buffer_ops.create_buffer_resource_from_addr(
                            arg_q, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * DK)
                        )
                        qfrag = []
                        qok = q4 < 2
                        q4e = qok.select(q4, fx.Int32(0))
                        for hb in range_constexpr(HBW):
                            q_dw = (rowc * H + head_base + Q.head[hb]) * (DK // 4) + 8 * q4
                            fr = []
                            for s_ in range_constexpr(4):
                                lo = buffer_ops.buffer_load(qr, q_dw + 32 * s_, vec_width=4, dtype=fx.Int32)
                                hi = buffer_ops.buffer_load(qr, q_dw + 32 * s_ + 4, vec_width=4, dtype=fx.Int32)
                                fr.append(_cat8(Vec(lo), Vec(hi)))
                            qd5 = (rowc * H + head_base + Q.head[hb]) * (DK // 4) + 128 + 8 * q4e
                            lo5 = buffer_ops.buffer_load(qr, qd5, vec_width=4, dtype=fx.Int32)
                            hi5 = buffer_ops.buffer_load(qr, qd5 + 4, vec_width=4, dtype=fx.Int32)
                            fr.append(_cat8(
                                Vec.from_elements([qok.select(lo5[k], fx.Int32(0)) for k in range_constexpr(4)], fx.Int32),
                                Vec.from_elements([qok.select(hi5[k], fx.Int32(0)) for k in range_constexpr(4)], fx.Int32),
                            ))
                            qfrag.append(fr)
                        _barrier()
                        _barrier()
                        S0 = qk(fx.Int32(0), qfrag)
                        st0 = softmax_first(S0, info.t0)
                        _barrier()
                        if const_expr(PERSIST):
                            info_nq = unit_info(geom_nq, unit_ptrs_fin(raw_nq))
                            has_nq = info_nq.live & (info_nq.nt > 0)
                            if has_nq:
                                nxt = stage_load(info_nq, kps_q)
                        results = [fx.as_ir_value(x) for x in st0]
                        for it, st_ in range(  # type: ignore[call-overload]
                            fx.Index(1), fx.Index(nt), fx.Index(1), init=[fx.as_ir_value(x) for x in st0]
                        ):
                            c = fx.Int32(it)
                            S = qk(c % NS, qfrag)
                            nst = softmax_next(S, c, info.t0 + c, c % 2, tuple(fx.Float32(st_[i]) for i in range(3 * HBW)))
                            _barrier()
                            results = yield [fx.as_ir_value(x) for x in nst]
                        pb = (nt - 1) % 2
                        for hb in range_constexpr(HBW):
                            R_, F_, L_ = (fx.Float32(results[3 * hb + i]) for i in range(3))
                            m0 = _ld_f32(mu_addr(pb, 0, hb))
                            m1 = _ld_f32(mu_addr(pb, 1, hb))
                            mm = _maxf_nn(m0, m1)
                            Rl = (mm - R_ > EMAX).select(mm, R_)
                            _st_f32(lds_fin + (Q.kg * H + Q.head[hb]) * 4, _xlane4(L_ * _exp2(F_ - Rl), _aadd))
                            _st_f32(lds_fin + (2 * H + Q.head[hb]) * 4, Rl)
                        if const_expr(PERSIST):
                            if has_nq:
                                stage_store(nxt, kps_q, ids_nxt)
                    else:
                        _barrier()
                        if const_expr(PERSIST):
                            info_nq = unit_info(geom_nq, unit_ptrs_fin(raw_nq))
                            if info_nq.live & (info_nq.nt > 0):
                                stage_store(stage_load(info_nq, kps_q), kps_q, ids_nxt)
                else:
                    _barrier()
                    if nt > 0:
                        _barrier()
                        _barrier()
                        for it_ in range(fx.Index(1), fx.Index(nt), fx.Index(1)):  # type: ignore[call-overload]
                            _barrier()
                _barrier()
            else:
                setup_pv()
                _barrier()
                if nt > 0:
                    if const_expr(PERSIST):
                        if warm:
                            for jj in range_constexpr(DMA_N):
                                dma_step(info.t0 + fx.Int32(NS - 2), jj, fx.Int32(NS - 2))
                        else:
                            for c0_ in range_constexpr(NS - 1):
                                for jj in range_constexpr(DMA_N):
                                    dma_step(info.t0 + fx.Int32(c0_), jj, fx.Int32(c0_))
                    else:
                        for c0_ in range_constexpr(NS - 1):
                            for jj in range_constexpr(DMA_N):
                                dma_step(info.t0 + fx.Int32(c0_), jj, fx.Int32(c0_))
                has_next = fx.Int32(0) > fx.Int32(1)
                raw_n = [fx.Int32(0) for _ in range_constexpr(4)]
                if const_expr(PERSIST):
                    geom_n = unit_geom(fx.Int32(unit_i) + 1)
                    raw_n = unit_ptrs_raw(geom_n)
                if nt > 0:
                    wait_dma(NS - 2)
                    _barrier()
                    wait_dma(NS - 3)
                    _barrier()
                    acc_f = init_acc
                    if nt > 1:
                        cnt = [0]

                        def fill1():
                            k = cnt[0]
                            cnt[0] += 1
                            if k >= 2 and k - 2 < DMA_N:
                                dma_step(info.t0 + fx.Int32(NS - 1), k - 2, fx.Int32((NS - 1) % NS))
                            _rocdl.sched_barrier(0)

                        acc_1 = pv_first(fx.Int32(0), fx.Int32(0), fill1)
                        for _ in range_constexpr(DMA_N + 2 - cnt[0]):
                            fill1()
                        wait_dma(NS - 3)
                        _barrier()
                        results = [fx.as_ir_value(x) for x in acc_1]
                        for it, st_ in range(  # type: ignore[call-overload]
                            fx.Index(2), fx.Index(nt), fx.Index(1), init=[fx.as_ir_value(x) for x in acc_1]
                        ):
                            acc_t = [Vec(st_[i]) for i in range_constexpr(4)]
                            c = fx.Int32(it)
                            dslot = (c + (NS - 2)) % NS
                            cnt = [0]

                            def fill():
                                k = cnt[0]
                                cnt[0] += 1
                                if k >= 2 and k - 2 < DMA_N:
                                    dma_step(info.t0 + c + (NS - 2), k - 2, dslot)
                                _rocdl.sched_barrier(0)

                            acc_n = pv_next((c - 1) % NS, (c - 1) % 2, acc_t, fill)
                            for _ in range_constexpr(DMA_N + 2 - cnt[0]):
                                fill()
                            wait_dma(NS - 3)
                            _barrier()
                            results = yield [fx.as_ir_value(x) for x in acc_n]
                        acc_l = [Vec(results[i]) for i in range_constexpr(4)]
                        acc_f = pv_next((nt - 1) % NS, (nt - 1) % 2, acc_l)
                    else:
                        acc_f = pv_first(fx.Int32(0), fx.Int32(0))
                    wait_dma(0)
                if const_expr(PERSIST):
                    ptrs_n = unit_ptrs_fin(raw_n)
                    info_n = unit_info(geom_n, ptrs_n)
                    has_next = info_n.live & (info_n.nt > 0)
                    if tx == 64 * NQW:
                        _llvm.store(_raw(has_next.select(fx.Int32(1), fx.Int32(0))), _lds_ptr(lds_rec), alignment=4)
                        for i_ in range_constexpr(4):
                            _llvm.store(_raw(ptrs_n[i_]), _lds_ptr(lds_rec + 4 * (i_ + 1)), alignment=4)
                _barrier()
                if const_expr(PERSIST):
                    if has_next:
                        for t_ in range_constexpr(NS - 2):
                            for jj in range_constexpr(DMA_N):
                                dma_step(fx.Int32(t_), jj, fx.Int32(t_), ids_nxt)
                if nt > 0:
                    m_f = _ld_f32(lds_fin + (2 * H + Pc.head) * 4)
                    l_f = _ld_f32(lds_fin + (0 * H + Pc.head) * 4) + _ld_f32(lds_fin + (1 * H + Pc.head) * 4)
                if live:
                    finalize(acc_f, m_f, l_f)

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_main: fx.Int64,
        arg_xtra: fx.Int64,
        arg_mip: fx.Int64,
        arg_mid: fx.Int64,
        arg_xip: fx.Int64,
        arg_xid: fx.Int64,
        arg_sink: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_ml: fx.Int64,
        arg_qs: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_units_x: fx.Int32,
        i32_wgs_x: fx.Int32,
        i32_S: fx.Int32,
        i32_m_lg: fx.Int32,
        i32_m_st: fx.Int32,
        i32_x_lg: fx.Int32,
        i32_x_st: fx.Int32,
        f32_sm: fx.Float32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_q, arg_main, arg_xtra, arg_mip, arg_mid, arg_xip, arg_xid, arg_sink, arg_out, arg_part, arg_ml,
            arg_qs, arg_ks, i32_T, i32_units_x, i32_wgs_x, i32_S, i32_m_lg, i32_m_st, i32_x_lg, i32_x_st, f32_sm,
        ).launch(grid=(i32_grid, 1, 1), block=(64 * NWV, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = {"waves_per_eu": -(-NWV // 4), **PRELOAD_HINTS}
    return launch


def compile_combine():
    """Fixed-order sum of the split partials: one 64-lane workgroup per (row, head), 512 latent dims (8 per lane)."""

    @flyc.kernel(name="sparse_mla_decode_hg_combine", known_block_size=[64, 1, 1])
    def kernel(
        arg_part: fx.Int64,
        arg_ml: fx.Int64,
        arg_out: fx.Int64,
        arg_sink: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_S: fx.Int32,
    ):
        lane = fx.thread_idx.x % 64
        bx = fx.block_idx.x
        row = bx // H
        head = bx % H
        live = row < i32_T
        rowc = live.select(row, fx.Int32(0))
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        pr = buffer_ops.create_buffer_resource_from_addr(
            arg_part, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * 8 * D * 4)
        )
        mlr = buffer_ops.create_buffer_resource_from_addr(
            arg_ml, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * 8 * 2 * 4)
        )
        orr = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D * 2)
        )
        ms, ls, wts, scs = [], [], [], []
        for s in range_constexpr(8):
            sc = (fx.Int32(s) < i32_S).select(fx.Int32(s), i32_S - 1)
            scs.append(sc)
            moff = ((rowc * H + head) * i32_S + sc) * 2
            m = fx.Float32(buffer_ops.buffer_load(mlr, moff, vec_width=1, dtype=fx.Float32))
            l = fx.Float32(buffer_ops.buffer_load(mlr, moff + 1, vec_width=1, dtype=fx.Float32))
            valid = fx.Int32(s) < i32_S
            ms.append(valid.select(m, neg_inf))
            ls.append(valid.select(l, fx.Float32(0.0)))
        M = neg_inf
        for s in range_constexpr(8):
            M = _maxf_nn(M, ms[s])
        mfin = M > neg_inf
        for s in range_constexpr(8):
            wts.append((mfin & (fx.Int32(s) < i32_S)).select(_exp2(ms[s] - M), fx.Float32(0.0)))
        sink = _ld_inv_f32(arg_sink + fx.Int64(head) * 4) * LOG2E
        lsum = fx.Float32(0.0)
        for s in range_constexpr(8):
            lsum = lsum + ls[s] * wts[s]
        den = lsum + _exp2(sink - M + PQ)
        ok = mfin & (den > 0)
        rv = ok.select(_ld_inv_f32(arg_ks) / ok.select(den, fx.Float32(1.0)), fx.Float32(0.0))
        for ch in range_constexpr(2):
            acc = zero4
            for s in range_constexpr(8):
                off = ((rowc * H + head) * i32_S + scs[s]) * D + 256 * ch + 4 * lane
                v = Vec(buffer_ops.buffer_load(pr, off, vec_width=4, dtype=fx.Float32))
                acc = Vec.from_elements([acc[k] + v[k] * wts[s] for k in range_constexpr(4)], fx.Float32)
            lo = _pk_bf16(acc[0] * rv, acc[1] * rv)
            hi = _pk_bf16(acc[2] * rv, acc[3] * rv)
            off = ((rowc * H + head) * D + 256 * ch + 4 * lane) // 2
            buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), orr, off, mask=live)

    @flyc.jit
    def launch(
        arg_part: fx.Int64,
        arg_ml: fx.Int64,
        arg_out: fx.Int64,
        arg_sink: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_S: fx.Int32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_part, arg_ml, arg_out, arg_sink, arg_ks, i32_T, i32_S).launch(
            grid=(i32_grid, 1, 1), block=(64, 1, 1), stream=stream
        )

    launch.kernel_name = "sparse_mla_decode_hg_combine"
    return launch
