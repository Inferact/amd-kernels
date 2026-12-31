# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Draft-block sliding-window attention over bf16 K/V pages, 8 query heads per KV head, head dim 128 (gfx950).

The chunk loop, the split partials and the cross-lane helpers follow ``swa_decode_fp8kv_gqa16_d128/kernel.py``; the
operand mapping is new: the MFMA N dimension is 16 query rows = 2 positions x 8 heads (query tile c holds positions
2 c, 2 c + 1), and K / V are bf16, so V^T is transposed in registers from 16-byte loads.

A workgroup is one (request, KV head, split), 4 waves: KV head h (of 1 or 2) serves query heads 8 h .. 8 h + 7 from
the pages ``h * head stride`` after the block's. The request's keys are cut in 32-key chunks, chunk i of the window
goes to wave (i mod 4 S) of the (request, KV head)'s 4 S waves. One wave step is one chunk for every query tile:

  S^T = K Q^T      v_mfma_f32_16x16x32_bf16, A = K (16 keys x 32 dims), B = Q^T (from LDS, staged once)
  online softmax   fp32 (exp2, the score scale folded into one FMA), lane (n, g) holds keys 8 g .. 8 g + 7
  O^T += V^T P^T   A = V^T (16 dims x 32 keys), B = P^T straight from S^T

S^T tile st's A row n is key 8 (n // 4) + 4 st + n % 4, so lane (n, g) of the two S^T tiles holds keys 8 g .. 8 g +
7 of query row n: P^T's operand without lane exchange. K: lane (n, g) loads its key's dims 32 g .. 32 g + 31 (k-step
ks = dims 32 g + 8 ks .., the same permutation on Q^T). V: lane (n, g) loads dims 8 n .. 8 n + 7 of keys 8 g + j
(j < 8, 16 B each); the MFMA for d-tile dt takes element dt of the 8 loads (v_perm_b32), so O^T tile dt holds dims
8 m + dt. The next chunk's loads are in flight while one is computed. O is rescaled only when a row's running max
grows (wave ballot). Loads past the sequence end read zero (the page's buffer extent); masked keys score -inf.

Splits: S = 1 writes the bf16 output; S > 1 writes each workgroup's unnormalised (O, max, sum) per query tile into
the partials, and ``combine`` (a second launch) merges them in split order: deterministic, no atomics.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

D = 128
HG = 8  # query heads per KV head
TOK_B = 2 * D * 2  # bytes per token: K then V, bf16
CH = 32  # keys per chunk
NW = 4  # waves per workgroup
NDT = 8  # d-tiles of O^T
NKS = 4  # k-steps of S^T
RAW = 64  # dwords a lane loads per chunk: K 2 x 4 x 16 B, V 8 x 16 B
LOG2E = 1.4426950409
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}

F, I = fx.Float32, fx.Int32


def _bits(f):
    return F(f).bitcast(I)


def _as_f32(i):
    return I(i).bitcast(F)


def _permlane_swap(op, d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return I(_llvm.extractvalue(T.i32, res, [0])), I(_llvm.extractvalue(T.i32, res, [1]))


def _maxf_nn(a, b):
    nnan = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return F(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=nnan).result)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE), ``a`` low (a native fptrunc: LLVM sees the v_exp hazard)."""
    return I(Vec.from_elements([F(a), F(b)], F).to(fx.BFloat16).bitcast(I)[0])


def _mfma(a4, b4, acc):
    """v_mfma_f32_16x16x32_bf16: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i], gets D[4q + e][i]."""
    a = Vec(a4).bitcast(fx.BFloat16)
    b = Vec(b4).bitcast(fx.BFloat16)
    return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, F), [a, b, acc, 0, 0, 0]))


def _exp2(x):
    return F(fx.rocdl.exp2(F.ir_type, F(x).ir_value()))


def _perm(hi, lo, sel):
    return I(_rocdl.perm_b32(I(hi), I(lo), I(sel)))


def _sb():
    fx.rocdl.sched_barrier(0)


def wave_chunks(window: int, splits: int) -> int:
    """The most chunks one wave attends: the window and the query block span one chunk more than they fill."""
    return -(-(-(-(window + 8) // CH) + 1) // (splits * NW))


def kv_row(row, kvh):
    """``row`` of KV head ``kvh`` in the [rows * KV heads, 8, 128] view of q, the output and the partials."""
    return row if kvh is None else row * 2 + kvh


def compile_main(ql: int, splits: int, window: int, causal: bool, block_size: int, kv_heads: int = 1):
    """``ql`` query positions per request (1..8), ``splits`` workgroups per (request, KV head), ``block_size`` tokens
    per page (a multiple of 32), ``kv_heads`` 1 or 2."""
    assert 1 <= ql <= 8 and splits >= 1 and block_size % CH == 0 and window >= CH and kv_heads in (1, 2)
    QL, S, W, BS, HKV = ql, splits, window, block_size, kv_heads
    QT = (QL + 1) // 2  # query tiles of 16 rows
    NWT = S * NW
    # page registers (lane l of register h: the page of the wave's chunk 64 h + l); one KV head: the host's min_splits
    NPG = 2 if HKV == 1 else -(-wave_chunks(W, S) // 64)
    HeadB = fx.Constexpr[int] if HKV == 1 else fx.Int64  # one KV head: not a kernel argument
    name = f"swa_draft_block_bf16kv_gqa8_d128_w32k_r{QL}_s{S}_w{W}_p{BS}" + ("_c" if causal else "")
    name += "" if HKV == 1 else "_kv2"

    @fx.struct
    class Shared:
        o: fx.Array[fx.Int32, NW * NDT * 64 * 4, 16]
        ml: fx.Array[fx.Float32, NW * QT * 2 * 64]
        q: fx.Array[fx.Int32, QT * NKS * 64 * 4, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_bt_s: fx.Int32,  # block-table row stride (elements)
        i32_page_b: fx.Int32,  # cache page stride (bytes)
        i64_head_b: HeadB,  # cache KV-head stride (bytes)
        arg_seq: fx.Int64,  # [reqs] int32
        arg_bt: fx.Int64,  # [reqs, stride] int32
        arg_q: fx.Int64,  # [reqs * QL, 8 HKV, 128] bf16
        arg_cache: fx.Int64,  # [pages, HKV, BS, 256] bf16 (K then V)
        arg_out: fx.Int64,  # [reqs * QL, 8 HKV, 128] bf16 (S = 1)
        arg_part: fx.Int64,  # S > 1: [reqs, HKV, S, QT, NDT + 1, 64, 4] fp32
        f32_c: fx.Float32,  # sm_scale * log2(e)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bx = fx.block_idx.x
        lane = tx % 64
        w = I(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        req = bx // (HKV * S)
        kvh = None if HKV == 1 else (bx // S) % HKV
        cache = arg_cache if HKV == 1 else arg_cache + fx.Int64(kvh) * i64_head_b
        split = bx % S
        req_ok = req < i32_reqs
        reqc = req_ok.select(req, I(0))
        neg_inf = F(float("-inf"))
        c = f32_c

        seqr = buffer_ops.create_buffer_resource_from_addr(arg_seq, num_records_bytes=0x7FFFFFF0)
        seq_len = I(fx.rocdl.readfirstlane(T.i32, I(buffer_ops.buffer_load(seqr, reqc, vec_width=1, dtype=I))))
        qlen = (req_ok & (seq_len >= QL)).select(I(QL), I(0))  # graph padding: no keys, nothing written
        ctx = seq_len - qlen
        k_lo = ctx - (W - 1)
        k_lo = (k_lo < 0).select(I(0), k_lo)
        c_first = k_lo // CH
        n_ch = (qlen > 0).select((seq_len + (CH - 1)) // CH - c_first, I(0))
        gw = split * NW + w
        n_my = (n_ch > gw).select((n_ch - gw + (NWT - 1)) // NWT, I(0))
        n_my = I(fx.rocdl.readfirstlane(T.i32, n_my))

        btr = buffer_ops.create_buffer_resource_from_addr(arg_bt, num_records_bytes=0x7FFFFFF0)
        pgs = []
        for h in range_constexpr(NPG):
            it_l = lane + 64 * h
            ok = it_l < n_my
            blk = ((c_first + gw + it_l * NWT) * CH) // BS
            pg = I(buffer_ops.buffer_load(btr, reqc * i32_bt_s + ok.select(blk, I(0)), vec_width=1, dtype=I))
            pgs.append(ok.select(pg, I(0)))

        def load_chunk(it):
            """This lane's K (2 tiles x 4 k-steps x 16 B) and V (8 keys x 16 B) dwords of the wave's chunk ``it``
            (past the wave's chunks: its first one, unused)."""
            itc = (it < n_my).select(it, I(0))
            ps = [I(fx.rocdl.readlane(T.i32, p, itc % 64)) for p in pgs]
            pg = ps[0]
            for h in range_constexpr(1, NPG):
                pg = (itc < 64 * h).select(pg, ps[h])
            cc = c_first + gw + itc * NWT
            tok0 = (cc * CH) % BS
            valid = seq_len - (cc * CH - tok0)
            valid = (valid > BS).select(I(BS), valid)
            valid = (valid < 0).select(I(0), valid)
            valid = I(fx.rocdl.readfirstlane(T.i32, valid))
            pr = buffer_ops.create_buffer_resource_from_addr(
                cache + fx.Int64(pg) * fx.Int64(i32_page_b), num_records_bytes=valid * TOK_B)
            raw = []
            for st in range_constexpr(2):
                kr = tok0 + 8 * (n // 4) + 4 * st + n % 4
                for ks in range_constexpr(NKS):
                    v = Vec(buffer_ops.buffer_load(pr, (kr * TOK_B + 64 * g + 16 * ks) // 4, vec_width=4, dtype=I))
                    raw += [v[i] for i in range_constexpr(4)]
            for j in range_constexpr(8):
                v = Vec(buffer_ops.buffer_load(pr, ((tok0 + 8 * g + j) * TOK_B + 2 * D + 16 * n) // 4, vec_width=4,
                                               dtype=I))
                raw += [v[i] for i in range_constexpr(4)]
            return raw

        # Q^T into LDS: (tile c, k-step ks, lane (n, g)) holds dims 32 g + 8 ks .. + 8 of row (2 c + n // 8, n % 8)
        qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=0x7FFFFFF0)
        NQI = (QT * NKS * 64 + 64 * NW - 1) // (64 * NW)
        q_items = []
        for k in range_constexpr(NQI):
            item = tx + k * (64 * NW)
            ci = item // (NKS * 64)
            ksi = (item // 64) % NKS
            li = item % 64
            t_i = 2 * ci + (li % 16) // 8
            h_i = li % 8
            ok = (item < QT * NKS * 64) & (t_i < QL)
            row = kv_row(reqc * QL + ok.select(t_i, I(0)), kvh)
            qv = Vec(buffer_ops.buffer_load(qr, ((row * HG + h_i) * D + 32 * (li // 16) + 8 * ksi) // 2, vec_width=4,
                                            dtype=I))
            qv = Vec.from_elements([ok.select(I(qv[i]), I(0)) for i in range_constexpr(4)], I)
            q_items.append((item, qv))
        _sb()
        raw0 = load_chunk(I(0))
        q_base = I(fx.ptrtoint(smem.q.ptr))
        for k in range_constexpr(NQI):
            item, qv = q_items[k]
            if item < QT * NKS * 64:
                _llvm.StoreOp(fx.as_ir_value(qv), _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"),
                                                                 fx.as_ir_value(fx.Int64(q_base + item * 16))),
                              alignment=16)

        def q_frag(ci, ks):
            return Vec(_llvm.load(T.vec(4, T.i32), _llvm.inttoptr(
                _ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int64(q_base + ((ci * NKS + ks) * 64 + lane) * 16))),
                alignment=16))

        # row (tile ci, lane n) sits at position ctx + 2 ci + n // 8 and sees [pos - W + 1, pos] (causal)
        pos = [ctx + 2 * ci + n // 8 for ci in range_constexpr(QT)]
        klo = [p - (W - 1) for p in pos]
        khi = [(p + 1) if causal else seq_len for p in pos]
        full_lo = ctx + (QL - 1) - (W - 1)
        full_hi = (ctx + 1) if causal else seq_len
        row_live = [(2 * ci + n // 8) < QL for ci in range_constexpr(QT)]

        zero4 = Vec.filled(4, 0.0, F)

        def attend(raw, k0, m_t, l_t, o_t):
            kf = [[Vec.from_elements(raw[st * 16 + ks * 4: st * 16 + ks * 4 + 4], I) for ks in range_constexpr(NKS)]
                  for st in range_constexpr(2)]
            s_all = [[zero4, zero4] for _ in range_constexpr(QT)]
            for ks in range_constexpr(NKS):
                for ci in range_constexpr(QT):
                    qv = q_frag(ci, ks)
                    s_all[ci] = [_mfma(kf[st][ks], qv, s_all[ci][st]) for st in range_constexpr(2)]
            a_all = [[s_all[ci][i // 4][i % 4] for i in range_constexpr(8)] for ci in range_constexpr(QT)]
            edge = (k0 < full_lo) | (k0 + CH > full_hi)
            if edge:
                key = k0 + 8 * g
                a_all = [[((key + i >= klo[ci]) & (key + i < khi[ci]) & row_live[ci]).select(a_all[ci][i], neg_inf)
                          for i in range_constexpr(8)] for ci in range_constexpr(QT)]
            m_n = []
            for ci in range_constexpr(QT):
                mx = a_all[ci][0]
                for i in range_constexpr(1, 8):
                    mx = _maxf_nn(mx, a_all[ci][i])
                m_n.append(_maxf_nn(m_t[ci], _xlane4(mx, _maxf_nn) * c))
            grew = m_n[0] > m_t[0]
            for ci in range_constexpr(1, QT):
                grew = grew | (m_n[ci] > m_t[ci])
            m_use = [(m_n[ci] == neg_inf).select(F(0.0), m_n[ci]) for ci in range_constexpr(QT)]
            if fx.Int64(fx.rocdl.ballot(T.i64, grew)) != fx.Int64(0):
                alphas = [_exp2(m_t[ci] - m_use[ci]) for ci in range_constexpr(QT)]
                o_t = [[o_t[ci][dt] * Vec.filled(4, alphas[ci], F) for dt in range_constexpr(NDT)]
                       for ci in range_constexpr(QT)]
                l_t = [l_t[ci] * alphas[ci] for ci in range_constexpr(QT)]
            pfs, l_o = [], []
            for ci in range_constexpr(QT):
                p = [_exp2(fx.math.fma(x, c, -m_use[ci])) for x in a_all[ci]]
                ps = p[0]
                for i in range_constexpr(1, 8):
                    ps = ps + p[i]
                l_o.append(l_t[ci] + ps)
                pfs.append(Vec.from_elements([_pk_bf16(p[2 * j], p[2 * j + 1]) for j in range_constexpr(4)], I))
            vraw = [raw[32 + 4 * j: 32 + 4 * j + 4] for j in range_constexpr(8)]
            vf = []
            for dt in range_constexpr(NDT):
                sel = 0x07060302 if dt % 2 else 0x05040100
                vf.append(Vec.from_elements(
                    [_perm(vraw[2 * wd + 1][dt // 2], vraw[2 * wd][dt // 2], sel) for wd in range_constexpr(4)], I))
            o_o = [[_mfma(vf[dt], pfs[ci], o_t[ci][dt]) for dt in range_constexpr(NDT)] for ci in range_constexpr(QT)]
            return m_n, l_o, o_o

        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()  # Q^T is in LDS

        init = [neg_inf for _ in range_constexpr(QT)] + [F(0.0) for _ in range_constexpr(QT)]
        init += [zero4 for _ in range_constexpr(QT * NDT)]
        init += raw0
        n_st = 2 * QT + QT * NDT
        results = init
        for it, st_ in range(fx.Index(0), fx.Index(n_my), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
            m_t = [F(st_[ci]) for ci in range_constexpr(QT)]
            l_t = [F(st_[QT + ci]) for ci in range_constexpr(QT)]
            o_t = [[Vec(st_[2 * QT + ci * NDT + dt]) for dt in range_constexpr(NDT)] for ci in range_constexpr(QT)]
            raw = [I(st_[n_st + i]) for i in range_constexpr(RAW)]
            it32 = I(it)
            raw_n = load_chunk(it32 + 1)
            _sb()
            k0 = (c_first + gw + it32 * NWT) * CH
            m_t, l_t, o_t = attend(raw, k0, m_t, l_t, o_t)
            state = m_t + l_t + [o for row in o_t for o in row] + raw_n
            results = yield [fx.as_ir_value(x) for x in state]

        # merge the 4 waves per query tile through LDS; tile ci is merged by wave ci % NW
        o_base = I(fx.ptrtoint(smem.o.ptr))
        ml = smem.ml.ptr
        for ci in range_constexpr(QT):
            ml[((w * QT + ci) * 2) * 64 + lane] = F(results[ci])
            ml[((w * QT + ci) * 2 + 1) * 64 + lane] = F(results[QT + ci])

        def lds_o(slot_w, dt):
            return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"),
                                  fx.as_ir_value(fx.Int64(o_base + ((slot_w * NDT + dt) * 64 + lane) * 16)))

        outr = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=0x7FFFFFF0)
        partr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=0x7FFFFFF0)
        for ci in range_constexpr(QT):
            if const_expr(ci > 0):
                fx.gpu.barrier()
            for dt in range_constexpr(NDT):
                _llvm.StoreOp(fx.as_ir_value(Vec(results[2 * QT + ci * NDT + dt]).bitcast(I)), lds_o(w, dt),
                              alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            if w == ci % NW:
                ms = [F(ml[((ww * QT + ci) * 2) * 64 + lane]) for ww in range_constexpr(NW)]
                big = ms[0]
                for ww in range_constexpr(1, NW):
                    big = _maxf_nn(big, ms[ww])
                big_raw = big
                big = (big == neg_inf).select(F(0.0), big)
                wt = [_exp2(ms[ww] - big) for ww in range_constexpr(NW)]
                l_tot = F(0.0)
                for ww in range_constexpr(NW):
                    l_tot = l_tot + F(ml[((ww * QT + ci) * 2 + 1) * 64 + lane]) * wt[ww]
                l_tot = _xlane4(l_tot, lambda x, y: x + y)
                acc = [zero4 for _ in range_constexpr(NDT)]
                for ww in range_constexpr(NW):
                    wv = Vec.filled(4, wt[ww], F)
                    for dt in range_constexpr(NDT):
                        part = Vec(_llvm.load(T.vec(4, T.i32), lds_o(ww, dt), alignment=16)).bitcast(F)
                        acc[dt] = acc[dt] + part * wv
                if const_expr(S == 1):
                    inv = (l_tot > F(0.0)).select(F(1.0) / l_tot, F(0.0))
                    live = row_live[ci] & (qlen > 0)
                    orow = kv_row(reqc * QL + 2 * ci + n // 8, kvh) * HG + n % 8
                    # lane holds dims 8 (4 g + e) + dt: dims 32 g + 8 e .. + 8 contiguous over dt
                    for e in range_constexpr(4):
                        val = Vec.from_elements([_pk_bf16(acc[2 * j][e] * inv, acc[2 * j + 1][e] * inv)
                                                 for j in range_constexpr(4)], I)
                        buffer_ops.buffer_store(val, outr, (orow * D + 32 * g + 8 * e) // 2, mask=live)
                else:
                    pbase = ((kv_row(reqc, kvh) * S + split) * QT + ci) * (NDT + 1)
                    for dt in range_constexpr(NDT):
                        buffer_ops.buffer_store(acc[dt].bitcast(I), partr, ((pbase + dt) * 64 + lane) * 4,
                                                mask=req_ok)
                    buffer_ops.buffer_store(Vec.from_elements([_bits(big_raw), _bits(l_tot), I(0), I(0)], I), partr,
                                            ((pbase + NDT) * 64 + lane) * 4, mask=req_ok)

    @flyc.jit
    def launch(i32_reqs: fx.Int32, i32_bt_s: fx.Int32, i32_page_b: fx.Int32, arg_seq: fx.Int64, arg_bt: fx.Int64,
               arg_q: fx.Int64, arg_cache: fx.Int64, arg_out: fx.Int64, arg_part: fx.Int64, f32_c: fx.Float32,
               i32_grid: fx.Int32, stream: fx.Stream, i64_head_b: HeadB = 0):
        kernel(i32_reqs, i32_bt_s, i32_page_b, i64_head_b, arg_seq, arg_bt, arg_q, arg_cache, arg_out, arg_part,
               f32_c).launch(grid=(i32_grid, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    # one wave per SIMD; (1, 1) also forbids two, with which the 3- and 4-row kernels return wrong softmax weights
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1 if HKV == 1 else (1, 1)}
    return launch


def compile_combine(ql: int, splits: int, kv_heads: int = 1):
    """Merge the S partials of every (request, KV head, query tile, d-tile) in split order: one wave each; lane
    (n, g) writes dims 8 (4 g + e) + dt of row n."""
    QL, S, HKV = ql, splits, kv_heads
    QT = (QL + 1) // 2
    name = f"swa_draft_block_bf16kv_gqa8_d128_w32k_combine_r{QL}_s{S}"
    name += "" if HKV == 1 else "_kv2"

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(i32_reqs: fx.Int32, arg_seq: fx.Int64, arg_part: fx.Int64, arg_out: fx.Int64):
        lane = fx.thread_idx.x % 64
        bx = fx.block_idx.x
        dt = bx % NDT
        ci = (bx // NDT) % QT
        req = bx // (NDT * QT * HKV)
        kvh = None if HKV == 1 else (bx // (NDT * QT)) % HKV
        n, g = lane % 16, lane // 16
        neg_inf = F(float("-inf"))
        seqr = buffer_ops.create_buffer_resource_from_addr(arg_seq, num_records_bytes=0x7FFFFFF0)
        req_ok = req < i32_reqs
        reqc = req_ok.select(req, I(0))
        seq_len = I(buffer_ops.buffer_load(seqr, reqc, vec_width=1, dtype=I))
        live = req_ok & (seq_len >= QL) & ((2 * ci + n // 8) < QL)
        partr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=0x7FFFFFF0)
        bases = [((kv_row(reqc, kvh) * S + sp) * QT + ci) * (NDT + 1) for sp in range_constexpr(S)]
        mls = [Vec(buffer_ops.buffer_load(partr, ((b + NDT) * 64 + lane) * 4, vec_width=2, dtype=I)) for b in bases]
        parts = [Vec(buffer_ops.buffer_load(partr, ((b + dt) * 64 + lane) * 4, vec_width=4, dtype=I)).bitcast(F)
                 for b in bases]
        bigs = [_as_f32(x[0]) for x in mls]
        top = bigs[0]
        for sp in range_constexpr(1, S):
            top = _maxf_nn(top, bigs[sp])
        top = (top == neg_inf).select(F(0.0), top)
        ws = [_exp2(b - top) for b in bigs]
        l_all = F(0.0)
        acc = Vec.filled(4, 0.0, F)
        for sp in range_constexpr(S):
            l_all = l_all + _as_f32(mls[sp][1]) * ws[sp]
            acc = acc + parts[sp] * Vec.filled(4, ws[sp], F)
        inv = (l_all > F(0.0)).select(F(1.0) / l_all, F(0.0))
        outr = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=0x7FFFFFF0)
        orow = kv_row(reqc * QL + 2 * ci + n // 8, kvh) * HG + n % 8
        for e in range_constexpr(4):
            bf = Vec.from_elements([F(acc[e] * inv)], F).to(fx.BFloat16).bitcast(fx.Int16)
            buffer_ops.buffer_store(bf[0], outr, orow * D + 8 * (4 * g + e) + dt, mask=live)

    @flyc.jit
    def launch(i32_reqs: fx.Int32, arg_seq: fx.Int64, arg_part: fx.Int64, arg_out: fx.Int64, i32_grid: fx.Int32,
               stream: fx.Stream):
        kernel(i32_reqs, arg_seq, arg_part, arg_out).launch(grid=(i32_grid, 1, 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
