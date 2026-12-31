# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sparse MQA decode attention over per-tensor e4m3 KV rows, head-group variant: a workgroup is a (query row, group of
``hg`` heads) unit, ``hg`` = 16, 32 or 64.

The head groups of a row land on one XCD (the L2 serves the key rows to all of them) and run concurrently, so a row
of few tokens spreads over ``64 / hg`` CUs and needs no split-KV combine. The key loop, the 4-slot DMA ring of 64-key
tiles (``global_load_async_lds``), the swizzle and the P / stats hand-off between the QK waves and the PV waves are
those of ``kernel.py``. What this file does differently:

- QK is ``v_mfma_scale_f32_16x16x128_f8f6f4`` on S^T = K Q^T: lane (head n, quad q) gets the 4 keys 4 q + r of a 16-key
  block, so a lane's softmax state is 4 keys of one head and the row sums stay per lane until the epilogue. 4 QK waves:
  2 key halves (the PV E8M0 scale is per 32 keys) x 2 head slots of 16 heads (hg = 16: one slot; hg = 64: 2 blocks of
  16 heads per wave).
- PV is ``v_mfma_scale_f32_32x32x64_f8f6f4`` on O^T = V^T P^T with P as e4m3 hi + residual terms: 4 waves (dims 128 g ..
  + 127 of the 32 heads), 8 for hg = 64 (2 head tiles x 4 dim groups); hg = 16 puts the residual term in the MFMA
  columns 16..31 and the epilogue adds the two halves. The first reference of the lazy softmax is SLACK above the tile's
  max, so a later tile that does not exceed it by 2^SLACK skips the recompute and the O rescale.
- A tile whose exponent is more than ``EMAX`` above the reference (scores of hundreds of log2 units: the MX scale and the
  fp32 accumulator cannot carry the jump) restarts the accumulator at that exponent: the QK waves write each block's
  exponent excess ``x`` and ``alpha`` (one ulp below 1 when the block's own exponent is above the reference, 0 when the
  reference moved by more than ``EMAX``) into ``pr``, the PV waves take their slow path when ``alpha < 1``, decide the
  restart from both blocks' ``x`` and zero the old sum. The sum ``L`` is relative to its own block's reference.
- The epilogue: the PV waves write O / sum rounded to bf16 as 1 KB rows into the ring's slots 2 and 3 (16-byte chunks
  XOR-swizzled by the row), then every wave applies the inverse RoPE and the MXFP8 quantization to 2 blocks of 32 dims.
- hg = 64 is persistent: a workgroup runs its units (rows ``j + k wgs`` of its XCD's chunk) one after the other, the
  ids list is double buffered in LDS, and the next unit's first two tiles load right after the last tile's barrier
  while the epilogue runs. The next unit's indptr entries pass in ``rec`` (LDS).
- Unit transitions (``warm_overlap``: hg = 64, MXFP8, workgroups of several units). Tile c of a unit sits in ring slot
  (sb + c) % 4, sb passed in ``rec``. A unit of 4 tiles or more with a next unit:
  - The QK waves stage the next unit's ids at tile nt - 3, and the PV waves load its tiles 0 / 1 in their last two
    iterations (the DMA steps past the end of the list).
  - The next unit then starts without B1 / B2: its QK waves run QK(0) and the first softmax at once, while the PV waves
    finalize into the two slots after those tiles and quantize. The PV waves sync on an LDS counter, not s_barrier,
    and take all 16 tasks (PV wave p: p and 15 - p, the RoPE tasks on SIMDs 0 and 3).
  - The prefetch flag comes from the QK waves through ``rec``, and the PV waves' wait for the next unit's tile 1
    precedes their epilogue stores (the vmcnt count is in order).
- The QK and PV waves run separate unit loops (one ``unit_body`` traced per role), so the compiler does not merge one
  role's pending loads into the other's state at the loop header (a vmcnt wait for the warm tile DMAs at every unit
  start), and it allocates registers per role.
- Epilogue cost: a block without RoPE is quantized from its bf16 pairs (the |x| max as an unsigned max of the bf16
  bit patterns, x * 2^k -> e4m3 by ``v_cvt_scalef32_pk_fp8_bf16``: the same bytes as the fp32 path at a third of the
  VALU); at hg = 64 the two RoPE tasks run on different SIMDs; the sink is first used after the key loop's last DMA
  wait, so its load does not make the PV waves wait (in order) for the previous unit's stores and the next unit's
  tile DMAs at the unit start.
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
    BN, D, EMAX, H, LAZY, LOG2E, MAXK, PPITCH, PQ, PRELOAD_HINTS, STAGES, TILE_B, TINY_F32,
    _aadd, _afma, _amul, _as_f32, _asub_t, _barrier, _bits, _cat8, _exp2, _g_ptr, _ld128, _ld_f32, _ld_inv_f32,
    _ld_inv_i32, _lds_ptr, _maxf_nn, _mfma16, _mfma32s, _pack4_fp8, _permlane_swap, _pk_bf16, _raw, _st64,
    _st_f32, _tr8, _unpack2_fp8, _waitcnt_vm, _xlane4, swz,
)  # fmt: skip

HEAD_GROUPS = (16, 32, 64)
OSTAGE = 2 * TILE_B  # the bf16 rows O / sum of the epilogue sit in the ring's slots 2 and 3
SLACK = 3.0  # log2 headroom of the first reference: later tiles rarely exceed it


def _pk_max_u16(a, b):
    """Lane-wise unsigned max of two packed u16 pairs (``v_pk_max_u16``)."""
    v2 = _ir.VectorType.get([2], _ir.IntegerType.get_signless(16))
    m = _llvm.UMaxOp(_llvm.bitcast(v2, fx.as_ir_value(fx.Int32(a))), _llvm.bitcast(v2, fx.as_ir_value(fx.Int32(b))))
    return fx.Int32(_llvm.bitcast(T.i32, m.result))


def _opaque_f32(x):
    """A copy the compiler cannot move or see through: the first use of a load (and its vmcnt wait) stays here."""
    return fx.Float32(_llvm.inline_asm(T.f32, [fx.as_ir_value(fx.Float32(x))], "v_mov_b32 $0, $1", "=v,v",
                                       has_side_effects=True))


def _opaque_i32(x):
    return fx.Int32(_llvm.inline_asm(T.i32, [fx.as_ir_value(fx.Int32(x))], "v_mov_b32 $0, $1", "=v,v",
                                     has_side_effects=True))


def _dma16(src, dst):
    _rocdl_ods.global_load_async_lds(src, dst, 16, 0, aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0))


def compile_sparse_mla_decode_hg(
    hg: int = 16, p_terms: int = 2, mxfp8: bool = True, has_extra: bool = True, warm_overlap: bool = False
):
    """``hg``: heads per workgroup. ``p_terms``: 2 = P as hi + residual e4m3, 1 = one e4m3 P. ``warm_overlap``: hg = 64,
    MXFP8, workgroups of several units: the transition overlap of the module docstring."""
    assert hg in HEAD_GROUPS and p_terms in (1, 2)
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
    NTASK = 8 * max(1, HG // 32)  # epilogue tasks: 2 blocks of 32 dims of 32 heads
    COLTERM = HG == 16 and p_terms == 2
    # epilogue tasks of wave w (round i: TASKS[w][i]); at 12 waves the RoPE tasks 7 and 15 would both run on SIMD 3
    # (waves 7 and 3): wave 2 takes task 15 (and wave 3 task 14)
    TASKS = [[w + NWV * i for i in range(-(-NTASK // NWV)) if w + NWV * i < NTASK] for w in range(NWV)]
    if NWV == 12 and NTASK == 16:
        TASKS[2][1], TASKS[3][1] = TASKS[3][1], TASKS[2][1]
    ROPE_WS = [w for w in range(NWV) if any(t % 8 == 7 for t in TASKS[w])]
    PV_TERMS = 1 if COLTERM else p_terms
    P_ROWS = p_terms * HG if HG >= 32 else 32
    P_BUF = P_ROWS * PPITCH
    ROWS_W = 64 // NPW  # key rows of a tile one PV wave loads
    DMA_PER_WAVE = ROWS_W // 2  # 1 KB DMA instructions per PV wave and tile
    WX = PERSIST and mxfp8 and warm_overlap
    name = (
        f"sparse_mla_decode_hg{HG}_p{p_terms}"
        + ("_mxfp8" if mxfp8 else "_bf16")
        + ("_x" if has_extra else "")
        + ("_wx" if WX else "")
    )

    @fx.struct
    class Shared:
        kv: fx.Array[fx.Uint8, NS * TILE_B, 16]
        p: fx.Array[fx.Uint8, 2 * P_BUF, 16]
        mu: fx.Array[fx.Float32, 2 * 2 * H]
        pr: fx.Array[fx.Int32, 2 * H * 4]
        fin: fx.Array[fx.Float32, 3 * H]
        ids: fx.Array[fx.Int32, 2 * MAXK]
        rec: fx.Array[fx.Int32, 8]
        ep: fx.Array[fx.Int32, 1]  # PV waves whose O rows are staged (all units so far)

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
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_out: fx.Int64,
        arg_osc: fx.Int64,
        arg_qs: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_units_x: fx.Int32,
        i32_wgs_x: fx.Int32,
        i32_m_lg: fx.Int32,
        i32_m_st: fx.Int32,
        i32_x_lg: fx.Int32,
        i32_x_st: fx.Int32,
        i32_cs_st: fx.Int32,
        i32_pos_b: fx.Int32,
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
        lds_p = fx.Int32(fx.ptrtoint(smem.p.ptr))
        lds_mu = fx.Int32(fx.ptrtoint(smem.mu.ptr))
        lds_pr = fx.Int32(fx.ptrtoint(smem.pr.ptr))
        lds_fin = fx.Int32(fx.ptrtoint(smem.fin.ptr))
        lds_ids = fx.Int32(fx.ptrtoint(smem.ids.ptr))
        lds_rec = fx.Int32(fx.ptrtoint(smem.rec.ptr))
        lds_ep = fx.Int32(fx.ptrtoint(smem.ep.ptr))
        if const_expr(WX):
            if tx == 0:
                _llvm.store(_raw(fx.Int32(0)), _lds_ptr(lds_ep), alignment=4)

        def ep_inc():
            _llvm.inline_asm(None, [], "s_waitcnt lgkmcnt(0)", "~{memory}", has_side_effects=True)
            if (tx % 64) == 0:
                _llvm.AtomicRMWOp(_llvm.AtomicBinOp.add, _lds_ptr(lds_ep), fx.Int32(1).ir_value(),
                                  _llvm.AtomicOrdering.monotonic, syncscope="workgroup", alignment=4)

        def ep_wait(unit_i):
            """Until all PV waves' O rows of this unit are staged (no s_barrier: the QK waves are in the next unit)."""
            res_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
            _llvm.inline_asm(
                res_ty, [fx.as_ir_value(lds_ep), fx.as_ir_value((fx.Int32(unit_i) + 1) * NPW)],
                "epw_a${:uid}:\n\tds_read_b32 $0, $2\n\ts_waitcnt lgkmcnt(0)\n\tv_readfirstlane_b32 $1, $0\n\t"
                "s_cmp_lt_i32 $1, $3\n\ts_cbranch_scc0 epw_b${:uid}\n\ts_sleep 1\n\ts_branch epw_a${:uid}\n"
                "epw_b${:uid}:",
                "=&v,=&s,v,s,~{scc},~{memory}", has_side_effects=True,
            )

        def uni(v):
            return fx.Int32(_rocdl.readfirstlane(T.i32, v))

        qs = _ld_inv_f32(arg_qs)
        ks = _ld_inv_f32(arg_ks)
        c_sc = f32_sm * qs * ks
        nu = (i32_units_x - jx + i32_wgs_x - 1) // i32_wgs_x
        nu = (jx < i32_units_x).select(nu, fx.Int32(0))
        def unit_body(unit_i, ROLE_Q):  # one unit; the QK and PV waves run separate unit loops (no merged role CFG)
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
                row = geom.unit // NHGU
                geom.head_base = (geom.unit % NHGU) * HG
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
                info.nt = info.live.select((n_row + (BN - 1)) // BN, fx.Int32(0))
                info.n_unit = (info.nt > 0).select(n_row, fx.Int32(0))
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
                        _llvm.store(_raw(base + fx.Int64(rowi) * D), _lds_ptr(buf + kp * 8), alignment=8)

            geom = unit_geom(unit_i)
            warm = fx.Int32(0) > fx.Int32(1)
            pf = fx.Int32(0) > fx.Int32(1)  # WX: tiles 0 / 1 were loaded by the previous unit
            sb = fx.Int32(0)  # ring slot of tile 0
            ptrs = [fx.Int32(0) for _ in range_constexpr(4)]
            if const_expr(PERSIST):
                if fx.Int32(unit_i) > 0:
                    warm = uni(_llvm.load(T.i32, _lds_ptr(lds_rec), alignment=4)) != 0
                if warm:
                    ptrs = [uni(_llvm.load(T.i32, _lds_ptr(lds_rec + 4 * (i_ + 1)), alignment=4)) for i_ in range_constexpr(4)]
                    if const_expr(WX):
                        pf = uni(_llvm.load(T.i32, _lds_ptr(lds_rec + 20), alignment=4)) != 0
                        sb = uni(_llvm.load(T.i32, _lds_ptr(lds_rec + 24), alignment=4))
                else:
                    ptrs = unit_ptrs(geom)
            else:
                ptrs = unit_ptrs(geom)
            info = unit_info(geom, ptrs)
            live, rowc, head_base, nt, n_unit = info.live, info.rowc, info.head_base, info.nt, info.n_unit

            def slot(x):
                """Ring slot of a non-negative tile position."""
                return (x & (NS - 1)) if WX else (x % NS)

            sbn = slot(sb + nt) if WX else fx.Int32(0)  # ring slot of the next unit's tile 0

            def ost(hi):
                """WX: LDS base of the staged O rows of heads 32 hi .. + 31, the two ring slots after the next unit's
                tiles 0 / 1."""
                return lds_kv + slot(sbn + 2 + hi) * TILE_B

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

                def kfrag(s):
                    return [
                        _cat8(_ld128(base + Q.koff[kb][0] + 128 * s), _ld128(base + Q.koff[kb][1] + 128 * s))
                        for kb in range_constexpr(2)
                    ]

                S = [[zero4, zero4] for _ in range_constexpr(HBW)]
                cur = kfrag(0)
                for s in range_constexpr(4):
                    nxt = kfrag(s + 1) if s < 3 else None
                    for kb in range_constexpr(2):
                        for hb in range_constexpr(HBW):
                            S[hb][kb] = _mfma16(cur[kb], qfrag[hb][s], S[hb][kb])
                    cur = nxt
                return S

            def e8m0i(e):
                byte = e + 127
                byte = (byte > 254).select(fx.Int32(254), byte)
                return (byte < 0).select(fx.Int32(0), byte)

            def masked(S, hb, c):
                sv = [S[hb][kb][r] for kb in range_constexpr(2) for r in range_constexpr(4)]
                if c == nt - 1:
                    rem = n_unit - c * BN - 32 * Q.kg - 4 * q4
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

            def softmax_first(S):
                """Tile 0: the block's own exponent (max score + SLACK - LAZY, rounded up)."""
                st = []
                for hb in range_constexpr(HBW):
                    sv = masked(S, hb, fx.Int32(0))
                    mx = _xlane4(lmax(sv), _maxf_nn)
                    m_use = fx.math.ceil(mx * c_sc - LAZY + SLACK)
                    ps = exps(sv, m_use)
                    write_p(ps, hb, fx.Int32(0))
                    _st_f32(mu_addr(fx.Int32(0), Q.kg, hb), m_use)
                    st += [neg_inf, m_use, lsum8(ps)]
                return st

            def softmax_next(S, c, buf, state):
                """Tile c >= 1: P relative to the reference of the earlier tiles, recomputed with the block's own exponent
                only where a score exceeds it by more than LAZY."""
                pb = (c - 1) % 2
                svs, Rns, alphas, pss, ovfs = [], [], [], [], []
                for hb in range_constexpr(HBW):
                    R = state[3 * hb]
                    mmax = _maxf_nn(_ld_f32(mu_addr(pb, 0, hb)), _ld_f32(mu_addr(pb, 1, hb)))
                    Rn = (mmax > R).select(mmax, R)
                    alphas.append((mmax - R > EMAX).select(fx.Float32(1.0), _exp2(R - Rn)))
                    sv = masked(S, hb, c)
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

            def dma_step(c, jj, slot, ids_b=None):
                kp = c * BN + kp_off[jj]
                kp = (kp > MAXK - 1).select(fx.Int32(MAXK - 1), kp)
                ids = ids_cur if ids_b is None else ids_b
                if const_expr(PERSIST):
                    w = fx.Int32(_llvm.load(T.i32, _lds_ptr(ids + kp * 4), alignment=4))
                    if const_expr(has_extra):
                        a = (
                            fx.Int64(arg_main)
                            + fx.Int64(w & fx.Int32(0x7FFFFFFF)) * D
                            + fx.Int64((w >> 31) & fx.Int32(1)) * (fx.Int64(arg_xtra) - fx.Int64(arg_main))
                        )
                    else:
                        a = fx.Int64(arg_main) + fx.Int64(w) * D
                else:
                    a = fx.Int64(_llvm.load(T.i64, _lds_ptr(ids + kp * 8), alignment=8))
                _dma16(_g_ptr(a + fx.Int64(dma_off[jj])), _lds_ptr(uni(lds_kv + slot * TILE_B + (DMA_PER_WAVE * wp + jj) * 1024)))

            def wait_dma(later):
                _waitcnt_vm(DMA_PER_WAVE * later)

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
                """O / (sum + sink) of this PV wave's dims, as bf16 rows (global, bf16 mode) or staged in LDS."""
                rv = ks / (l_f + _exp2(sink2 * LOG2E - m_f + PQ))
                if const_expr(COLTERM):
                    comb = []
                    for d in range_constexpr(4):
                        el = []
                        for e in range_constexpr(16):
                            a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(acc_f[d][e]), _bits(acc_f[d][e]))
                            el.append(_as_f32(a) + _as_f32(b))
                        comb.append(Vec.from_elements(el, fx.Float32))
                    acc_f = comb
                if const_expr(not mxfp8):
                    orr = buffer_ops.create_buffer_resource_from_addr(
                        arg_out, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D * 2)
                    )
                    for d in range_constexpr(4):
                        x = acc_f[d]
                        head = head_base + Pc.head
                        for a in range_constexpr(4):
                            lo = _pk_bf16(x[4 * a] * rv, x[4 * a + 1] * rv)
                            hi = _pk_bf16(x[4 * a + 2] * rv, x[4 * a + 3] * rv)
                            dim = 128 * dg + 32 * d + 8 * a + 4 * hh
                            off = ((rowc * H + head) * D + dim) // 2
                            if const_expr(HG == 16):
                                buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), orr, off, mask=l32 < 16)
                            else:
                                buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), orr, off)
                else:
                    # rows of 1 KB at two ring slots (WX: the two after the next unit's tiles 0 / 1), the 16-byte chunk
                    # index XORed with the row (bank-conflict free)
                    r8 = Pc.head & 7
                    if const_expr(WX):
                        orow = ost(ht0) + l32 * 1024 + 256 * dg + 8 * hh
                    else:
                        orow = lds_kv + OSTAGE + Pc.head * 1024 + 256 * dg + 8 * hh
                    xr = [16 * (c0 ^ r8) for c0 in range_constexpr(8)]
                    for d in range_constexpr(4):
                        x = acc_f[d]
                        for a in range_constexpr(4):
                            lo = _pk_bf16(x[4 * a] * rv, x[4 * a + 1] * rv)
                            hi = _pk_bf16(x[4 * a + 2] * rv, x[4 * a + 3] * rv)
                            c_ = 4 * d + a
                            addr = orow + (16 * (c_ - (c_ & 7))) + xr[c_ & 7]
                            if const_expr(HG == 16):
                                if l32 < 16:
                                    _st64(addr, Vec.from_elements([lo, hi], fx.Int32))
                            else:
                                _st64(addr, Vec.from_elements([lo, hi], fx.Int32))

            def load_cs():
                """cos / sin of the 16 pairs of this lane's rope block (waves 7 and 15 quantize dims 448..511)."""
                pos = uni(_ld_inv_i32(arg_pos + fx.Int64(rowc) * i32_pos_b))
                cs_row = arg_cs + fx.Int64(pos) * fx.Int64(i32_cs_st) * 4
                vv = []
                for half in range_constexpr(2):
                    for q_ in range_constexpr(4):
                        c4 = Vec(
                            _llvm.load(
                                T.vec(4, T.f32),
                                _g_ptr(cs_row + fx.Int64(32 * half + 16 * (lane % 2) + 4 * q_) * 4),
                                alignment=16,
                            )
                        )
                        vv += [fx.Float32(c4[k]) for k in range_constexpr(4)]
                return vv

            def quantize_rows(wxp=False):
                """All waves: the bf16 rows in LDS -> inverse RoPE -> MXFP8 codes and E8M0 scales. A task is the block
                pair 2 (t % 8), + 1 of the heads 32 (t // 8) .. + 31 (wave w: the tasks w, w + NWV)."""
                ocr = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D)
                )
                osr = buffer_ops.create_buffer_resource_from_addr(
                    arg_osc, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D // 32)
                )

                def store(dw8, sbf, blk, head):
                    ok = head < HG
                    off = ((rowc * H + head_base + head) * D + blk * 32) // 4
                    buffer_ops.buffer_store(Vec.from_elements(dw8[0:4], fx.Int32), ocr, off, mask=ok)
                    buffer_ops.buffer_store(Vec.from_elements(dw8[4:8], fx.Int32), ocr, off + 4, mask=ok)
                    buffer_ops.buffer_store(
                        sbf.to(fx.Int32).to(fx.Int8),
                        osr,
                        rowc * (H * D // 32) + (head_base + head) * (D // 32) + blk,
                        mask=ok,
                    )

                def task_bf16(dws, blk, head):
                    """A block without RoPE (its values are the bf16 rows): |x| max as an unsigned max of the bf16 bit
                    patterns, e4m3 codes by the scaled convert of the bf16 pairs (division by 2^(sbf - 127): the bytes
                    of the fp32 path ``x * 2^(127 - sbf)``)."""
                    m = [fx.Int32(dws[j]) & fx.Int32(0x7FFF7FFF) for j in range_constexpr(16)]
                    for _ in range_constexpr(4):
                        m = [_pk_max_u16(m[2 * i], m[2 * i + 1]) for i in range_constexpr(len(m) // 2)]
                    hi16 = m[0] >> 16
                    lo16 = m[0] & fx.Int32(0xFFFF)
                    amax = _maxf_nn(fx.Float32(TINY_F32), _as_f32((hi16 > lo16).select(hi16, lo16) << 16))
                    sbf = fx.math.ceil(fx.math.log2(amax / fx.Float32(448.0))) + fx.Float32(127.0)
                    sbf = fx.arith.minimumf(fx.arith.maximumf(sbf, fx.Float32(0.0)), fx.Float32(254.0))
                    sc = fx.Float32(fx.math.exp2(sbf - fx.Float32(127.0)))
                    dw8 = []
                    for a in range_constexpr(8):
                        p_ = _llvm.mlir_undef(Vec.make_type(2, fx.Int16))
                        for k in range_constexpr(2):
                            src = Vec.from_elements([fx.Int32(dws[2 * a + k])], fx.Int32).bitcast(fx.BFloat16)
                            p_ = _rocdl_ods.cvt_scalef32_pk_fp8_bf16(
                                Vec.make_type(2, fx.Int16), p_, fx.as_ir_value(src), fx.as_ir_value(sc), k == 1
                            )
                        dw8.append(fx.Int32(Vec(p_).bitcast(fx.Int32)[0]))
                    store(dw8, sbf, blk, head)

                def task(t):
                    blk = 2 * (t % 8) + lane % 2
                    head = lane // 2 + 32 * (t // 8)
                    if const_expr(WX):
                        base = ost(t // 8) + (lane // 2) * 1024 + 128 * (t % 8)
                    else:
                        base = lds_kv + OSTAGE + head * 1024 + 128 * (t % 8)
                    t8 = (4 * (lane % 2)) ^ (head & 7)
                    dws = []
                    for j in range_constexpr(4):
                        v4 = _ld128(base + 16 * (t8 ^ j))
                        dws += [v4[0], v4[1], v4[2], v4[3]]
                    if t % 8 != 7:
                        task_bf16(dws, blk, head)
                    else:
                        task_rope(dws, blk, head)

                def task_rope(dws, blk, head):
                    """Blocks 14 / 15: the inverse RoPE in fp32, then the fp32 quantization."""
                    vals = []
                    for j in range_constexpr(16):
                        vals += [_as_f32(fx.Int32(dws[j]) << 16), _as_f32(fx.Int32(dws[j]) & fx.Int32(-65536))]
                    rot = []
                    for i in range_constexpr(16):
                        ev, od = vals[2 * i], vals[2 * i + 1]
                        rot += [
                            fx.math.fma(ev, cs_vals[i], od * cs_vals[16 + i]),
                            fx.math.fma(od, cs_vals[i], -(ev * cs_vals[16 + i])),
                        ]
                    vals = rot
                    amax = fx.Float32(TINY_F32)
                    for i in range_constexpr(32):
                        amax = _maxf_nn(amax, _as_f32(_bits(vals[i]) & fx.Int32(0x7FFFFFFF)))
                    sbf = fx.math.ceil(fx.math.log2(amax / fx.Float32(448.0))) + fx.Float32(127.0)
                    sbf = fx.arith.minimumf(fx.arith.maximumf(sbf, fx.Float32(0.0)), fx.Float32(254.0))
                    rs = fx.Float32(fx.math.exp2(fx.Float32(127.0) - sbf))
                    dw8 = [
                        _pack4_fp8(vals[4 * a] * rs, vals[4 * a + 1] * rs, vals[4 * a + 2] * rs, vals[4 * a + 3] * rs)
                        for a in range_constexpr(8)
                    ]
                    store(dw8, sbf, blk, head)

                if const_expr(wxp):  # WX epilogue: PV wave p takes tasks p and 15 - p (RoPE: p = 0 / 7, SIMDs 0 / 3)
                    for i_ in range_constexpr(2):
                        task((w8 - NQW) if i_ == 0 else (15 - (w8 - NQW)))
                for i_ in range_constexpr(0 if wxp else -(-NTASK // NWV)):
                    if w8 + NWV * i_ < NTASK:
                        t_ = w8 + NWV * i_
                        for w_ in range_constexpr(NWV):
                            if const_expr(i_ < len(TASKS[w_]) and TASKS[w_][i_] != w_ + NWV * i_):
                                t_ = (w8 == w_).select(fx.Int32(TASKS[w_][i_]), t_)
                        task(t_)

            rope_wave = w8 == ROPE_WS[0]  # the waves whose tasks quantize dims 448..511
            for w_ in ROPE_WS[1:]:
                rope_wave = rope_wave | (w8 == w_)
            pfx = fx.Int32(0)  # WX: this unit ends with the WX epilogue (a next unit of >= 4 tiles prefetched)

            def rope_w(pfv):
                if const_expr(WX):
                    return ((pfv != 0) & ((w8 == NQW) | (w8 == NQW + 7))) | ((pfv == 0) & rope_wave)
                return rope_wave
            cs_vals = [fx.Float32(0.0) for _ in range_constexpr(32)]
            # every wave loads a sink (the QK waves' is unused) outside any branch: its first use is after the key
            # loop's last DMA wait (``_opaque_f32`` below), so the in-order vmcnt wait for it costs nothing
            wps_ = (w8 - NQW + NWV) % NWV % NPW
            sink_head = (l32 % 16) if HG == 16 else (32 * ((wps_ // 4) if NPW == 8 else 0) + l32)
            sink2 = fx.Float32(_llvm.load(T.f32, _g_ptr(arg_sink + fx.Int64(head_base + sink_head) * 4), alignment=4))
            init_acc = [zero16 for _ in range_constexpr(4)]
            m_f = neg_inf
            l_f = fx.Float32(0.0)
            acc_f = init_acc
            if const_expr(ROLE_Q):
                setup_qk()
                kps_q = [tx + 64 * NQW * k for k in range_constexpr(MAXK // (64 * NQW))]
                nxt = [fx.Int32(0) for _ in range_constexpr(2 * (MAXK // (64 * NQW)))]
                has_nq = fx.Int32(0) > fx.Int32(1)
                if const_expr(PERSIST):
                    geom_nq = unit_geom(fx.Int32(unit_i) + 1)
                    raw_nq = unit_ptrs_raw(geom_nq)
                if Q.on:
                    if nt > 0:
                        qr = buffer_ops.create_buffer_resource_from_addr(
                            arg_q, num_records_bytes=fx.Int64(i32_T) * fx.Int64(H * D)
                        )
                        qfrag = []
                        for hb in range_constexpr(HBW):
                            q_dw = (rowc * H + head_base + Q.head[hb]) * (D // 4) + 8 * q4
                            fr = []
                            for s_ in range_constexpr(4):
                                lo = buffer_ops.buffer_load(qr, q_dw + 32 * s_, vec_width=4, dtype=fx.Int32)
                                hi = buffer_ops.buffer_load(qr, q_dw + 32 * s_ + 4, vec_width=4, dtype=fx.Int32)
                                fr.append(_cat8(Vec(lo), Vec(hi)))
                            qfrag.append(fr)
                        if not pf:  # B1 (ids staged), B2 (tile 0 landed); a pf unit's tile 0 landed before B final
                            _barrier()
                            _barrier()
                        S0 = qk(sb, qfrag)
                        st0 = softmax_first(S0)
                        _barrier()
                        if const_expr(PERSIST):
                            info_nq = unit_info(geom_nq, unit_ptrs_fin(raw_nq))
                            has_nq = info_nq.live & (info_nq.nt > 0)
                            if const_expr(WX):
                                pfx = (has_nq & (nt >= 4)).select(fx.Int32(1), fx.Int32(0))
                                if tx == 0:  # for the PV waves: no VMEM wait of theirs in the key loop
                                    _llvm.store(_raw(pfx), _lds_ptr(lds_rec + 28), alignment=4)
                            if has_nq:
                                nxt = stage_load(info_nq, kps_q)
                        results = [fx.as_ir_value(x) for x in st0]
                        for it, st_ in range(  # type: ignore[call-overload]
                            fx.Index(1), fx.Index(nt), fx.Index(1), init=[fx.as_ir_value(x) for x in st0]
                        ):
                            c = fx.Int32(it)
                            S = qk(slot(sb + c), qfrag)
                            nst = softmax_next(S, c, c % 2, tuple(fx.Float32(st_[i]) for i in range(3 * HBW)))
                            if const_expr(WX):
                                # the next unit's ids before its tiles 0 / 1 load in this unit's last two PV iterations;
                                # opaque copies keep the conversion here instead of at the loop entry (a vmcnt wait)
                                if has_nq & (c == nt - 3):
                                    stage_store([_opaque_i32(v) for v in nxt], kps_q, ids_nxt)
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
                            if has_nq & ((nt < 4) if WX else (nt > 0)):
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
                if const_expr(mxfp8):
                    if rope_w(pfx):
                        cs_vals = load_cs()
            else:
                setup_pv()
                if not pf:
                    _barrier()  # B1
                if nt > 0:
                    if const_expr(PERSIST):
                        if warm:
                            if not pf:
                                for jj in range_constexpr(DMA_PER_WAVE):
                                    dma_step(fx.Int32(NS - 2), jj, slot(sb + NS - 2))
                        else:
                            for c0_ in range_constexpr(NS - 1):
                                for jj in range_constexpr(DMA_PER_WAVE):
                                    dma_step(fx.Int32(c0_), jj, fx.Int32(c0_))
                    else:
                        for c0_ in range_constexpr(NS - 1):
                            for jj in range_constexpr(DMA_PER_WAVE):
                                dma_step(fx.Int32(c0_), jj, fx.Int32(c0_))
                has_next = fx.Int32(0) > fx.Int32(1)
                raw_n = [fx.Int32(0) for _ in range_constexpr(4)]
                if const_expr(PERSIST):
                    geom_n = unit_geom(fx.Int32(unit_i) + 1)
                    raw_n = unit_ptrs_raw(geom_n)
                pf_i = fx.Int32(0)  # WX: this unit loads the next unit's tiles 0 / 1 in its last two iterations
                if nt > 0:
                    if not pf:
                        wait_dma(NS - 2)
                        _barrier()  # B2
                        wait_dma(NS - 3)
                    _barrier()  # B3
                    if pf:  # tile 2's slot held the previous unit's staged O rows
                        for jj in range_constexpr(DMA_PER_WAVE):
                            dma_step(fx.Int32(NS - 2), jj, slot(sb + NS - 2))
                    acc_f = init_acc
                    if nt > 1:
                        cnt = [0]

                        def fill1():
                            k = cnt[0]
                            cnt[0] += 1
                            if k >= 2 and k - 2 < DMA_PER_WAVE:
                                dma_step(fx.Int32(NS - 1), k - 2, slot(sb + NS - 1))
                            _rocdl.sched_barrier(0)

                        acc_1 = pv_first(sb, fx.Int32(0), fill1)
                        for _ in range_constexpr(DMA_PER_WAVE + 2 - cnt[0]):
                            fill1()
                        wait_dma(NS - 3)
                        _barrier()
                        if const_expr(WX):
                            pf_i = uni(_llvm.load(T.i32, _lds_ptr(lds_rec + 28), alignment=4))
                        results = [fx.as_ir_value(x) for x in acc_1]
                        for it, st_ in range(  # type: ignore[call-overload]
                            fx.Index(2), fx.Index(nt), fx.Index(1), init=[fx.as_ir_value(x) for x in acc_1]
                        ):
                            acc_t = [Vec(st_[i]) for i in range_constexpr(4)]
                            c = fx.Int32(it)
                            dslot = slot(sb + c + (NS - 2))
                            cnt = [0]
                            # past the end of the list: the next unit's tiles 0 / 1 (pf), else padding rows
                            nx = (pf_i != 0) & (c + (NS - 2) >= nt)
                            tix = nx.select(c + (NS - 2) - nt, c + (NS - 2))
                            idb = nx.select(ids_nxt, ids_cur)

                            def fill():
                                k = cnt[0]
                                cnt[0] += 1
                                if k >= 2 and k - 2 < DMA_PER_WAVE:
                                    dma_step(tix, k - 2, dslot, idb)
                                _rocdl.sched_barrier(0)

                            acc_n = pv_next(slot(sb + c - 1), (c - 1) % 2, acc_t, fill)
                            for _ in range_constexpr(DMA_PER_WAVE + 2 - cnt[0]):
                                fill()
                            wait_dma(NS - 3)
                            _barrier()
                            results = yield [fx.as_ir_value(x) for x in acc_n]
                        acc_l = [Vec(results[i]) for i in range_constexpr(4)]
                        acc_f = pv_next(slot(sb + nt - 1), (nt - 1) % 2, acc_l)
                    else:
                        acc_f = pv_first(sb, fx.Int32(0))
                    if pf_i != 0:
                        wait_dma(1)  # the next unit's tile 0 (its QK(0) starts at B final); tile 1 before the epilogue
                    else:
                        wait_dma(0)
                sink2 = _opaque_f32(sink2)
                if const_expr(PERSIST):
                    ptrs_n = unit_ptrs_fin(raw_n)
                    info_n = unit_info(geom_n, ptrs_n)
                    has_next = info_n.live & (info_n.nt > 0)
                    if tx == 64 * NQW:
                        _llvm.store(_raw(has_next.select(fx.Int32(1), fx.Int32(0))), _lds_ptr(lds_rec), alignment=4)
                        for i_ in range_constexpr(4):
                            _llvm.store(_raw(ptrs_n[i_]), _lds_ptr(lds_rec + 4 * (i_ + 1)), alignment=4)
                        if const_expr(WX):
                            _llvm.store(_raw(pf_i), _lds_ptr(lds_rec + 20), alignment=4)
                            _llvm.store(_raw(sbn), _lds_ptr(lds_rec + 24), alignment=4)
                _barrier()
                if const_expr(PERSIST):
                    if has_next & (pf_i == 0):
                        for t_ in range_constexpr(NS - 2):
                            for jj in range_constexpr(DMA_PER_WAVE):
                                dma_step(fx.Int32(t_), jj, slot(sbn + t_), ids_nxt)
                if nt > 0:
                    m_f = _ld_f32(lds_fin + (2 * H + Pc.head) * 4)
                    l_f = _ld_f32(lds_fin + (0 * H + Pc.head) * 4) + _ld_f32(lds_fin + (1 * H + Pc.head) * 4)
                if pf_i != 0:
                    wait_dma(0)  # the next unit's tile 1 (QK(1) reads it after B3)
                if const_expr(mxfp8):
                    if rope_w(pf_i):
                        cs_vals = load_cs()
                if live:
                    finalize(acc_f, m_f, l_f)
                pfx = pf_i
            if const_expr(WX):
                if const_expr(not ROLE_Q):
                    ep_inc()
                if pfx != 0:  # the QK waves are already in the next unit (its QK(0) + softmax)
                    if const_expr(not ROLE_Q):
                        ep_wait(unit_i)
                        if live:
                            quantize_rows(True)
                else:
                    _barrier()
                    if live:
                        quantize_rows(False)
            elif const_expr(mxfp8):
                _barrier()
                if live:
                    quantize_rows()

        # the roles iterate their own loop: the compiler does not merge the QK branch's pending loads into the PV
        # waves' state at the loop header (spurious vmcnt waits for the warm tile DMAs at every unit start)
        if isq:
            for unit_i in range(fx.Index(0), fx.Index(nu), fx.Index(1)):  # type: ignore[call-overload]
                unit_body(unit_i, True)
        else:
            for unit_i in range(fx.Index(0), fx.Index(nu), fx.Index(1)):  # type: ignore[call-overload]
                unit_body(unit_i, False)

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
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_out: fx.Int64,
        arg_osc: fx.Int64,
        arg_qs: fx.Int64,
        arg_ks: fx.Int64,
        i32_T: fx.Int32,
        i32_units_x: fx.Int32,
        i32_wgs_x: fx.Int32,
        i32_m_lg: fx.Int32,
        i32_m_st: fx.Int32,
        i32_x_lg: fx.Int32,
        i32_x_st: fx.Int32,
        i32_cs_st: fx.Int32,
        i32_pos_b: fx.Int32,
        f32_sm: fx.Float32,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_q, arg_main, arg_xtra, arg_mip, arg_mid, arg_xip, arg_xid, arg_sink, arg_pos, arg_cs, arg_out,
            arg_osc, arg_qs, arg_ks, i32_T, i32_units_x, i32_wgs_x, i32_m_lg, i32_m_st, i32_x_lg, i32_x_st,
            i32_cs_st, i32_pos_b, f32_sm,
        ).launch(grid=(i32_grid, 1, 1), block=(64 * NWV, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = {"waves_per_eu": -(-NWV // 4), **PRELOAD_HINTS}
    return launch
