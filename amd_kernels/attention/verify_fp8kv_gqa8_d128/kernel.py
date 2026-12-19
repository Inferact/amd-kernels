# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from vllm-project/vllm (https://github.com/vllm-project/vllm/pull/74420),
# vllm/v1/attention/ops/flydsl_kernels/gqa_verify_hd128.py at 7882b8473f:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative-verify attention of full-attention layers over fp8 K/V pages (gfx950, FlyDSL).

The per-wave chunk loop (direct K / V loads two chunks ahead, V staged in wave-private LDS and read transposed by
``ds_read_tr8_b64``, the QK / PV MFMA tiling and the rescale threshold) and the single-wave mode's length-balanced
grid of four workgroups per CU are adapted from ``gqa_verify_hd128`` in vllm-project/vllm#74420.

Every request has ``ql`` query positions at the end of its sequence (causal inside the block) and 8 query heads
per KV head, so its ``8 ql`` query rows share one KV stream. K / V are e4m3 (one per-tensor scale each), stored
per token as 128 K bytes then 128 V bytes; they are widened to bf16 (exact), bf16 Q, fp32 scores, online softmax
in fp32 (exp2), P rounded to bf16, fp32 accumulation. The K scale folds into the score scale, the V scale into
the combine; a partial's normalized O is fp16 (a weighted mean of e4m3 V values, within the fp16 range).

Query columns: an MFMA tile is 16 columns = 2 positions x 8 heads (column n: position 2 j + n // 8 of tile j,
head n % 8), ``ceil(ql / 2)`` tiles per request; lane (n, g) of a wave holds column n, head dims 16 dt + 4 g .. + 4
of O for every d-tile dt.

Work: every workgroup serves one request. The ``G`` workgroups (one per CU with 4 waves, four per CU with 1 wave) are
shared out in proportion to the requests' chunk pairs (``_balance``, computed on device from ``seq_lens``), so a
request's time tracks its KV bytes over its share of the CUs. A workgroup's range is split into contiguous runs of
whole chunk pairs, one per wave; each wave keeps the next two chunks' K / V loads in flight while it computes the
current pair. The waves merge through LDS and leave the range's normalized O (fp16 rows) and log2-sum-exp in partial
slot ``wg``; ``combine`` merges a request's slots in workgroup order (deterministic).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops

from . import CH, MAX_QL

D = 128
HD2 = D // 2
HG = 8  # query heads per KV head
TOK_B = 2 * D
NDT = D // 16
NW = 4
LDS_MAX = 160 * 1024  # bytes per workgroup (gfx950)
NS = 2  # chunks per loop step
RESCALE = 8.0  # log2 headroom before the running max is raised
M_INIT = -1.0e30
LOG2E = 1.4426950409
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def tiles(ql: int) -> int:
    return (ql + 1) // 2


def part_floats(ql: int) -> int:
    """Dwords per partial slot: normalized O rows in fp16 ([ql][8 heads][128]) then the log2-sum-exp in fp32
    ([ql][8 heads])."""
    return ql * HG * (D // 2 + 1)


def _global_i32_ptr(addr_i64):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _permlane_swap(op, d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(_llvm.extractvalue(T.i32, res, [1]))


def _nnan():
    return _ir.Attribute.parse("#arith.fastmath<nnan>")


def _maxf_nn(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=_nnan()).result)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE), ``a`` low (a native fptrunc: LLVM sees its hazards)."""
    return fx.Int32(Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0])


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _popcount_ballot(pred):
    bits = fx.rocdl.ballot(T.i64, pred)
    return fx.Int32(_llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [fx.as_ir_value(fx.Int64(bits))], [], []))


def _scan(x, lane):
    """Inclusive prefix sum over the wave's lanes."""
    for sh in (1, 2, 4, 8, 16, 32):
        src = (lane >= sh).select((lane - sh) * 4, fx.Int32(0))
        got = fx.Int32(fx.rocdl.ds_bpermute(T.i32, fx.as_ir_value(src), fx.as_ir_value(x)))
        x = x + (lane >= sh).select(got, fx.Int32(0))
    return x


def _balance(arg_seq, i32_reqs, lane, ql, i32_g):
    """One request per workgroup: per lane l (request l) its sequence length, chunk count, chunk-pair units, workgroup
    count w (in proportion to the units, at least one each, at most one per unit, ``i32_g`` at most in all) and first
    workgroup."""
    seq_p = _global_i32_ptr(arg_seq)
    ok = lane < i32_reqs
    s = fx.Int32(seq_p[ok.select(lane, fx.Int32(0))])
    s = ok.select(s, fx.Int32(0))
    nch = (s >= ql).select((s + (CH - 1)) // CH, fx.Int32(0))
    units = (nch + NS - 1) // NS
    live = units > 0
    total = fx.Int32(fx.rocdl.readlane(T.i32, _scan(units, lane), 63))
    nlive = _popcount_ballot(live)
    share = ((i32_g - nlive) * units) // (total > 0).select(total, fx.Int32(1))
    w0 = live.select(share + 1, fx.Int32(0))
    w0 = (w0 < units).select(w0, units)
    end0 = _scan(w0, lane)
    left = i32_g - fx.Int32(fx.rocdl.readlane(T.i32, end0, 63))
    # the leftover workgroups go one each to the first requests with more units than workgroups
    room = live & (w0 < units)
    bits = fx.Int64(fx.rocdl.ballot(T.i64, room))
    below = fx.Int32(fx.rocdl.mbcnt_hi(T.i32, fx.as_ir_value(fx.Int32(bits >> 32)), fx.as_ir_value(
        fx.Int32(fx.rocdl.mbcnt_lo(T.i32, fx.as_ir_value(fx.Int32(bits)), fx.as_ir_value(fx.Int32(0)))))))
    extra = (room & (below < left)).select(fx.Int32(1), fx.Int32(0))
    wl = w0 + extra
    start = end0 - w0 + (below < left).select(below, left)
    return s, nch, units, wl, start


def _raw(v):
    return v if isinstance(v, _ir.Value) else v.ir_value()


def _f32(v):
    return arith.constant(float(v), type=T.f32)


def _fence():
    fx.rocdl.sched_barrier(0x78F)


def _allreduce_groups(x_f32, use_max):
    """max or sum over lanes L, L^16, L^32, L^48 of an fp32 value."""
    v = _raw(x_f32)
    for op in ("permlane32_swap", "permlane16_swap"):
        bits = arith.bitcast(T.i32, v)
        pair = _ir.Type.parse("!llvm.struct<(i32, i32)>")
        sw = getattr(_rocdl, op)(pair, bits, bits, False, True)
        fa = arith.bitcast(T.f32, _llvm.extractvalue(T.i32, sw, [0]))
        fb = arith.bitcast(T.f32, _llvm.extractvalue(T.i32, sw, [1]))
        v = arith.maximumf(fa, fb) if use_max else arith.addf(fa, fb)
    return v


def _cvt8(lo_word, hi_word):
    """Eight e4m3 (two dwords) -> eight bf16."""
    one = _f32(1.0)
    parts = []
    for w in (lo_word, hi_word):
        for sel in (False, True):
            pr = _rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), _raw(w), one, sel)
            parts.append(fx.Vector(pr).bitcast(fx.Int32)[0])
    return _raw(fx.Vector.from_elements(parts, fx.Int32).bitcast(fx.BFloat16))


def _v2(x):
    return fx.Vector.from_elements([fx.Float32(x), fx.Float32(x)], fx.Float32)


def _half(vec4, hi):
    v = fx.Vector(vec4, shape=4, dtype=fx.Float32)
    return v.shuffle(v, [2, 3] if hi else [0, 1])


def _max4(vec):
    return arith.maximumf(arith.maximumf(_raw(vec[0]), _raw(vec[1])), arith.maximumf(_raw(vec[2]), _raw(vec[3])))


def compile_verify(ql: int, block_size: int, waves: int = NW):
    """``ql``: query positions per request (1..10). ``block_size``: tokens per page (a multiple of 32). ``waves``: waves
    per workgroup (4 or 1)."""
    assert 1 <= ql <= MAX_QL and block_size % CH == 0 and waves in (1, NW)
    QL, BS = ql, block_size
    NT = tiles(QL)
    # up to 4 query tiles the loop streams KV; with more it is bound by its compute chain, where an early refill pays
    REFILL_AFTER_QK = NT <= 4
    PF = part_floats(QL)
    LSE0 = QL * HG * D // 2
    O_END = NDT * NT
    N_END = O_END + NT
    T_END = N_END + NT
    L_END = T_END + NT
    LOADS = 8  # 16-byte loads per chunk and lane: 4 K, 4 V
    WAVE_B = 2 * CH * D  # V of two chunks in LDS per wave
    TILE_B = waves * NDT * 64 * 16  # one query tile's merge: every wave's O
    ML_B = NT * waves * 2 * 64 * 4  # every tile's (m, l) of every wave, outside the V staging
    QROW_B = D * 2 + 16  # LDS bytes per (position, head) Q row, padded against bank conflicts
    # query tiles merged per round: as many as fit next to the Q rows with 4 waves (one workgroup per CU); one with
    # a single wave (four workgroups per CU share the LDS)
    MR = 1
    if waves == NW:
        MR = max(r for r in range(1, NT + 1) if max(waves * WAVE_B, r * TILE_B) + ML_B + QL * HG * QROW_B <= LDS_MAX)
    ML0 = max(waves * WAVE_B, MR * TILE_B)
    Q0 = ML0 + ML_B
    LDS_B = Q0 + QL * HG * QROW_B
    assert LDS_B <= LDS_MAX
    QITEMS = QL * HG * (D * 2 // 16)  # 16-byte Q pieces per workgroup
    name = f"verify_fp8kv_bf16mfma_gqa8_d128_q{QL}_p{BS}" + ("" if waves == NW else f"_w{waves}")

    @fx.struct
    class Shared:
        v: fx.Array[fx.Int8, LDS_B, 16]

    @flyc.kernel(name=name, known_block_size=[64 * waves, 1, 1])
    def kernel(
        # the arguments the first KV loads depend on come first, in the preloaded kernarg registers
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,  # workgroups
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_q_s: fx.Int32,  # q row stride (elements)
        i32_head_b: fx.Int32,
        arg_seq: fx.Int64,
        arg_bt: fx.Int64,
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        i32_hkv: fx.Int32,
        f32_c: fx.Float32,  # sm_scale * log2(e)
        arg_ks: fx.Int64,
        arg_part: fx.Int64,
        i32_part_bytes: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        vptr = smem.v.ptr
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        kvh = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        li, g = lane % 16, lane // 16
        f32p = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
        c_scale = _raw(f32_c * fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_ks))[0]))
        c_pair = _v2(c_scale)
        inv_c = arith.divf(_f32(1.0), c_scale)
        neg_inf = fx.Float32(float("-inf"))

        s_lane = nch_lane = u_lane = w_lane = st_lane = req = fx.Int32(0)
        if i32_reqs == 1:
            # one request: _balance in closed form, min(G, units) workgroups from workgroup 0
            s_lane = fx.Int32(_global_i32_ptr(arg_seq)[0])
            nch_lane = (s_lane >= QL).select((s_lane + (CH - 1)) // CH, fx.Int32(0))
            u_lane = (nch_lane + NS - 1) // NS
            w_lane = (u_lane < i32_g).select(u_lane, i32_g)
            st_lane = fx.Int32(0)
            req = (w_lane <= wg).select(fx.Int32(1), fx.Int32(0))
        else:
            s_lane, nch_lane, u_lane, w_lane, st_lane = _balance(arg_seq, i32_reqs, lane, QL, i32_g)
            # requests (padding ones included, w = 0) that end at or before this workgroup
            req = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, _popcount_ballot((lane < i32_reqs) & (st_lane + w_lane <= wg)))
            )

        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_reqs * QL) * fx.Int64(i32_q_s) * 2
        )
        btr = buffer_ops.create_buffer_resource_from_addr(arg_bt, num_records_bytes=fx.Int64(0x7FFFFFF0))
        head = arg_cache + fx.Int64(kvh * i32_head_b)
        page_b = fx.Int64(i32_page_b)
        # KV byte offsets within a chunk. K: key 16 mt + li, dims 64 hh + 16 g .. + 16
        k_offs = [li * TOK_B + hh * HD2 + g * 16 for hh in range_constexpr(2)]
        # V: lane l stages keys lane // 4 + 16 u (permuted so the transposed reads see 8-key runs), 16 B of
        # dims 64 hh + 16 (l % 4 ^ key bits) .. + 16
        v_keys = []
        for u in range_constexpr(2):
            kp = lane // 4 + 16 * u
            gp = kp // 8
            ip = kp % 8
            v_keys.append((ip < 4).select(gp * 4 + ip, gp * 4 + ip + 12))
        v_offs = []
        for hh in range_constexpr(2):
            for u in range_constexpr(2):
                kp = lane // 4 + 16 * u
                logical = fx.Int32(arith.xori(_raw(lane % 4), _raw((kp // 4) % 4)))
                v_offs.append(v_keys[u] * TOK_B + D + hh * HD2 + logical * 16)
        lds_base = w * WAVE_B

        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        o_lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, vptr), fx.make_layout(MR * waves * NDT * 64 * 4, 1)),
            fx.make_layout(4, 1),
        )
        ml_base = ML0 // 4  # dwords
        ml = fx.recast_iter(fx.Int32, vptr)

        if req < i32_reqs:
            seq_len = fx.Int32(fx.rocdl.readlane(T.i32, s_lane, req))
            nch = fx.Int32(fx.rocdl.readlane(T.i32, nch_lane, req))
            units = fx.Int32(fx.rocdl.readlane(T.i32, u_lane, req))
            wr = fx.Int32(fx.rocdl.readlane(T.i32, w_lane, req))
            st_r = fx.Int32(fx.rocdl.readlane(T.i32, st_lane, req))
            idx = wg - st_r
            per_u = units // wr
            rem = units % wr
            a = (idx * per_u + (idx < rem).select(idx, rem)) * NS
            b = a + (per_u + (idx < rem).select(fx.Int32(1), fx.Int32(0))) * NS
            b = (b < nch).select(b, nch)
            if b > a:
                ctx = seq_len - QL
                last_page = (seq_len - 1) // BS
                last_chunk = nch - 1
                per = ((b - a + waves - 1) // waves + NS - 1) // NS * NS
                begin = a + w * per
                begin = (begin < b).select(begin, b)
                end = begin + per
                end = (end < b).select(end, b)
                interior = (ctx + 1) // CH
                interior = (interior < end).select(interior, end)
                interior = (interior > begin).select(interior, begin)
                row_base = req * i32_bt_s

                def col_tok(n):
                    t = n // HG
                    return (t < QL - 1).select(t, fx.Int32(QL - 1))

                def page_id(chunk):
                    p0 = chunk // (BS // CH)
                    p0 = (p0 < last_page).select(p0, last_page)
                    return fx.Int32(buffer_ops.buffer_load(btr, row_base + p0, vec_width=1, dtype=fx.Int32))

                def clamp(chunk):
                    return (chunk < last_chunk).select(chunk, last_chunk)

                def issue(chunk, pid):
                    # one descriptor per chunk, sized to the chunk's keys below seq_len and empty past the wave's
                    # range, so chunks past the range make no memory request. Past seq_len, V reads zero but K keys
                    # 16..31 do not (soffset is outside the bounds check): the score mask covers them.
                    chunk_c = clamp(chunk)
                    pid_s = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(pid)))
                    base = head + fx.Int64(pid_s) * page_b + fx.Int64(((chunk_c % (BS // CH)) * CH) * TOK_B)
                    keys = seq_len - chunk * CH
                    keys = (keys < CH).select(keys, fx.Int32(CH))
                    keys = (chunk < end).select(keys, fx.Int32(0))
                    kv = buffer_ops.create_buffer_resource_from_addr(base, num_records_bytes=keys * TOK_B)
                    loads = []
                    for mt in range_constexpr(2):
                        for hh in range_constexpr(2):
                            loads.append(buffer_ops.buffer_load(
                                kv, k_offs[hh] // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=16 * mt * TOK_B
                            ))
                    _fence()  # K ahead of V: a wait on the K registers leaves V in flight
                    for idx in range_constexpr(4):
                        loads.append(buffer_ops.buffer_load(kv, v_offs[idx] // 4, vec_width=4, dtype=fx.Int32))
                    return loads

                def prepare(loaded, stage):
                    kraw = loaded[:4]
                    vraw = loaded[4:]
                    vbase = lds_base + stage * (CH * D)
                    for hh in range_constexpr(2):
                        for u in range_constexpr(2):
                            fx.ptr_store(
                                fx.Vector(vraw[hh * 2 + u], shape=4, dtype=fx.Int32),
                                vptr + fx.Int64(vbase + hh * (CH * HD2) + u * 1024 + lane * 16),
                            )
                    return kraw, vbase

                def scores(chunk, kraw, masked):
                    accs = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(2 * NT)]
                    for mt in range_constexpr(2):
                        for hh in range_constexpr(2):
                            words = fx.Vector(kraw[mt * 2 + hh], shape=4, dtype=fx.Int32)
                            ka0 = _cvt8(words[0], words[1])
                            ka1 = _cvt8(words[2], words[3])
                            for nt in range_constexpr(NT):
                                accs[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                                    T.f32x4, [ka0, qf[nt * 4 + hh * 2], accs[mt * NT + nt], 0, 0, 0]
                                )
                            for nt in range_constexpr(NT):
                                accs[mt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                                    T.f32x4, [ka1, qf[nt * 4 + hh * 2 + 1], accs[mt * NT + nt], 0, 0, 0]
                                )
                    s = []
                    for mt in range_constexpr(2):
                        for nt in range_constexpr(NT):
                            sv = fx.Vector(accs[mt * NT + nt], shape=4, dtype=fx.Float32)
                            if fx.const_expr(masked):
                                qpos = ctx + col_tok(li + 16 * nt)
                                elems = []
                                for j in range_constexpr(4):
                                    key = chunk * CH + mt * 16 + g * 4 + j
                                    ok = (key <= qpos) & (chunk < end)
                                    elems.append(ok.select(sv[j], neg_inf))
                                sv = fx.Vector.from_elements(elems, fx.Float32)
                            s.append(sv)
                    return s

                def finish(chunk, s, vbase, o_acc, negm, thr, l_run, masked):
                    lmax = []
                    need = None
                    for nt in range_constexpr(NT):
                        mx = arith.maximumf(_max4(s[nt]), _max4(s[NT + nt]))
                        lmax.append(mx)
                        hit = arith.cmpf(arith.CmpFPredicate.OGT, mx, _raw(thr[nt]))
                        need = hit if need is None else arith.ori(need, hit)
                    vote = fx.Int64(_rocdl.ballot(T.i64, need))
                    if vote != fx.Int64(0):
                        negm_new, thr_new, l_new = [], [], []
                        o_new = list(o_acc)
                        for nt in range_constexpr(NT):
                            mx = _allreduce_groups(lmax[nt], True)
                            m_old = arith.subf(_f32(0.0), _raw(fx.Vector(negm[nt], shape=2, dtype=fx.Float32)[0]))
                            mn = arith.maximumf(m_old, arith.mulf(mx, c_scale))
                            alpha = fx.rocdl.exp2(T.f32, arith.subf(m_old, mn))
                            negm_new.append(_raw(_v2(arith.subf(_f32(0.0), mn))))
                            thr_new.append(arith.mulf(arith.addf(mn, _f32(RESCALE)), inv_c))
                            l_new.append(_raw(fx.Vector(l_run[nt], shape=2, dtype=fx.Float32) * fx.Float32(alpha)))
                            for dt in range_constexpr(NDT):
                                o_new[dt * NT + nt] = _raw(
                                    fx.Vector(o_acc[dt * NT + nt], shape=4, dtype=fx.Float32) * fx.Float32(alpha)
                                )
                        negm, thr, l_run, o_acc = negm_new, thr_new, l_new, o_new

                    pf = []
                    l_out = []
                    for nt in range_constexpr(NT):
                        nm = fx.Vector(negm[nt], shape=2, dtype=fx.Float32)
                        ps = []
                        for mt in range_constexpr(2):
                            for h2 in range_constexpr(2):
                                z = fx.Vector(
                                    fmath.fma(_raw(_half(s[mt * NT + nt], h2)), _raw(c_pair), _raw(nm)),
                                    shape=2,
                                    dtype=fx.Float32,
                                )
                                ps.extend(fx.Float32(fx.rocdl.exp2(T.f32, _raw(z[j]))) for j in range(2))
                        t = fx.Vector.from_elements(ps[:4], fx.Float32) + fx.Vector.from_elements(ps[4:], fx.Float32)
                        l_out.append(
                            _raw(fx.Vector(l_run[nt], shape=2, dtype=fx.Float32) + (_half(t, False) + _half(t, True)))
                        )
                        pf.append(_raw(fx.Vector.from_elements(ps, fx.Float32).to(fx.BFloat16)))

                    out = [_raw(x) for x in o_acc]
                    kp = g * 8 + li // 2
                    swz = (kp // 4) % 4

                    def v_read(dt):
                        hh, mt4 = dt // 4, dt % 4
                        phys = fx.Int32(arith.xori(_raw(fx.Int32(mt4)), _raw(swz)))
                        addr = vbase + hh * (CH * HD2) + kp * HD2 + phys * 16 + (li % 2) * 8
                        return _rocdl.ds_read_tr8_b64(T.vec(2, T.i32), fx.to_llvm_ptr(vptr + fx.Int64(addr))).result

                    # the next V tile's read goes out before this tile's MFMAs, so its LDS latency overlaps them
                    raw = v_read(0)
                    for dt in range_constexpr(NDT):
                        pair = fx.Vector(raw, shape=2, dtype=fx.Int32)
                        if fx.const_expr(dt + 1 < NDT):
                            raw = v_read(dt + 1)
                        vf = _cvt8(pair[0], pair[1])
                        for nt in range_constexpr(NT):
                            out[dt * NT + nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [vf, pf[nt], out[dt * NT + nt], 0, 0, 0]
                            )
                    return out, [_raw(x) for x in negm], [_raw(x) for x in thr], l_out

                def group_step(c0, st, masked):
                    o_a = list(st[:O_END])
                    n_a = list(st[O_END:N_END])
                    t_a = list(st[N_END:T_END])
                    l_a = list(st[T_END:L_END])
                    pids = [fx.Int32(x) for x in st[L_END + LOADS * NS : L_END + LOADS * NS + NS]]
                    nxt = [_raw(page_id(clamp(c0 + 2 * NS + j))) for j in range_constexpr(NS)]
                    refill = []
                    for j in range_constexpr(NS):
                        kraw, vb = prepare(list(st[L_END + LOADS * j : L_END + LOADS * (j + 1)]), j % 2)
                        if fx.const_expr(REFILL_AFTER_QK):
                            s = scores(c0 + j, kraw, masked)
                            fx.rocdl.sched_barrier(0)  # the QK MFMAs (the K's last reads) stay above the refill
                            # the refill goes out once this slot's K is consumed, so it can land in its registers
                            refill.extend(issue(c0 + NS + j, pids[j]))
                            _fence()
                        else:
                            refill.extend(issue(c0 + NS + j, pids[j]))
                            _fence()
                            s = scores(c0 + j, kraw, masked)
                        o_a, n_a, t_a, l_a = finish(c0 + j, s, vb, o_a, n_a, t_a, l_a, masked)
                        _fence()
                    return o_a + n_a + t_a + l_a + refill + nxt

                o0 = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(NDT * NT)]
                n0 = [_raw(_v2(_f32(-M_INIT))) for _ in range(NT)]
                t0 = [arith.mulf(_f32(M_INIT + RESCALE), inv_c) for _ in range(NT)]
                l0 = [_raw(fx.full(2, 0.0, fx.Float32)) for _ in range(NT)]
                ngroups = (interior - begin) // NS
                mid = begin + ngroups * NS
                tail_groups = (end - mid + NS - 1) // NS
                pid0 = [page_id(clamp(begin + j)) for j in range_constexpr(NS)]
                _fence()
                # Q rows (position, head) of this KV head, 16-byte pieces lane-linear into LDS, once per workgroup.
                # Loaded after the first page ids and before the KV (vmcnt retires in issue order, so the Q stores'
                # waits then leave the KV loads in flight); a lane past the last piece loads it again and stores nothing.
                q_put = []
                for k in range_constexpr((QITEMS + 64 * waves - 1) // (64 * waves)):
                    item = tx + k * (64 * waves)
                    full = (k + 1) * 64 * waves <= QITEMS
                    it = item if full else (item < QITEMS).select(item, fx.Int32(QITEMS - 1))
                    r_q = it // (D * 2 // 16)
                    piece = it % (D * 2 // 16)
                    src = (req * QL + r_q // HG) * i32_q_s + (kvh * HG + r_q % HG) * D + piece * 8
                    q_put.append((item, full, Q0 + r_q * QROW_B + piece * 16,
                                  buffer_ops.buffer_load(qr, src // 2, vec_width=4, dtype=fx.Int32)))
                _fence()
                ids0 = [_raw(page_id(clamp(begin + NS + j))) for j in range_constexpr(NS)]
                slots0 = []
                for j in range_constexpr(NS):
                    slots0.extend(issue(begin + j, pid0[j]))
                _fence()
                # the partials' arguments are needed from here on (not preloaded)
                pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i32_part_bytes)
                # the request's slot range for the combine, after the slots (workgroup idx 0 always has chunks)
                meta = (i32_g * i32_hkv * PF + req * 2) + lane
                buffer_ops.buffer_store(
                    (lane == 0).select(st_r, wr), pr, meta, mask=(idx == 0) & (kvh == 0) & (w == 0) & (lane < 2)
                )
                for item, full, q_lds, raw4 in q_put:
                    if fx.const_expr(full) or item < QITEMS:
                        fx.ptr_store(Vec(raw4), vptr + fx.Int64(q_lds))
                fx.gpu.barrier()
                qf = []
                for nt in range_constexpr(NT):
                    n = li + 16 * nt
                    r_q = col_tok(n) * HG + n % HG
                    for hh in range_constexpr(2):
                        for ks in range_constexpr(2):
                            q_off = Q0 + r_q * QROW_B + (hh * HD2 + g * 16 + ks * 8) * 2
                            raw4 = fx.ptr_load(vptr + fx.Int64(q_off), T.vec(4, T.i32))
                            qf.append(_raw(Vec(raw4).bitcast(fx.BFloat16)))

                init = o0 + n0 + t0 + l0 + slots0 + ids0

                for gi, st in range(0, ngroups, 1, init=init):  # type: ignore[call-overload]
                    c0 = begin + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                    fin = yield group_step(c0, st, False)
                for gi, st in range(0, tail_groups, 1, init=list(fin)):  # type: ignore[call-overload]
                    c0 = mid + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                    fin2 = yield group_step(c0, st, True)

                # merge through LDS, MR query tiles a round: every wave writes its NDT d-tiles of each, then wave w
                # reduces and stores d-tiles w NDT / waves .. (w + 1) NDT / waves of each. With several waves, every
                # wave first writes its (m, l) of every tile and wave w computes the weights, 1 / l and the LSE of tiles
                # w, w + waves, ... once for all
                pbase = (wg * i32_hkv + kvh) * PF
                if fx.const_expr(waves == 1):
                    for r0 in range_constexpr(0, NT, MR):
                        rt = list(range(r0, min(NT, r0 + MR)))
                        fx.gpu.barrier()  # the merge area overlaps the V staging and the previous round's reads
                        for j in rt:
                            jw = (j - r0) * waves + w
                            m_v = fx.Vector(fin2[O_END + j], shape=2, dtype=fx.Float32)
                            m_w = fx.Float32(m_v[0]) * fx.Float32(-1.0)
                            l2 = fx.Vector(fin2[T_END + j], shape=2, dtype=fx.Float32)
                            ml[ml_base + (jw * 2) * 64 + lane] = _bits(m_w)
                            ml[ml_base + (jw * 2 + 1) * 64 + lane] = _bits(l2[0] + l2[1])
                            for dt in range_constexpr(NDT):
                                r_w = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                                r_w.store(fx.Vector(fin2[dt * NT + j], shape=4, dtype=fx.Float32).bitcast(fx.Int32))
                                fx.copy(lds_atom, r_w, fx.slice(o_lds, (None, (jw * NDT + dt) * 64 + lane)))
                        fx.gpu.barrier()
                        for j in rt:
                            t_j = 2 * j + li // HG
                            row_j = t_j * HG + li % HG
                            j0 = (j - r0) * waves
                            ms = [_as_f32(ml[ml_base + ((j0 + ww) * 2) * 64 + lane]) for ww in range_constexpr(waves)]
                            big = ms[0]
                            for ww in range_constexpr(1, waves):
                                big = _maxf_nn(big, ms[ww])
                            wt = [_exp2(ms[ww] - big) for ww in range_constexpr(waves)]
                            l_tot = fx.Float32(0.0)
                            for ww in range_constexpr(waves):
                                l_tot = l_tot + _as_f32(ml[ml_base + ((j0 + ww) * 2 + 1) * 64 + lane]) * wt[ww]
                            l_tot = _xlane4(l_tot, lambda x_, y_: x_ + y_)
                            inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
                            for h2 in range_constexpr(NDT // waves):
                                dt = (NDT // waves) * w + h2
                                acc = Vec.filled(4, 0.0, fx.Float32)
                                for ww in range_constexpr(waves):
                                    r_c = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                                    fx.copy(lds_atom, fx.slice(o_lds, (None, ((j0 + ww) * NDT + dt) * 64 + lane)), r_c)
                                    acc = acc + Vec(r_c.load()).bitcast(fx.Float32) * Vec.filled(4, wt[ww], fx.Float32)
                                acc = acc * Vec.filled(4, inv, fx.Float32)
                                o_off = pbase + (row_j * D + 16 * dt + 4 * g) // 2
                                buffer_ops.buffer_store(acc.to(fx.Float16).bitcast(fx.Int32), pr, o_off, mask=t_j < QL)
                            lse = (l_tot > fx.Float32(0.0)).select(big + fx.math.log2(l_tot), neg_inf)
                            buffer_ops.buffer_store(
                                _bits(lse), pr, pbase + LSE0 + row_j, mask=(w == 0) & (g == 0) & (t_j < QL)
                            )
                else:
                    for j in range_constexpr(NT):
                        jw = j * waves + w
                        m_w = fx.Float32(fx.Vector(fin2[O_END + j], shape=2, dtype=fx.Float32)[0]) * fx.Float32(-1.0)
                        l2 = fx.Vector(fin2[T_END + j], shape=2, dtype=fx.Float32)
                        ml[ml_base + (jw * 2) * 64 + lane] = _bits(m_w)
                        ml[ml_base + (jw * 2 + 1) * 64 + lane] = _bits(l2[0] + l2[1])

                    def chain_read(jt):
                        sl = ml_base + jt * (waves * 2 * 64)
                        ms = [_as_f32(ml[sl + (ww * 2) * 64 + lane]) for ww in range_constexpr(waves)]
                        ls = [_as_f32(ml[sl + (ww * 2 + 1) * 64 + lane]) for ww in range_constexpr(waves)]
                        return ms, ls

                    def chain(jt, ms, ls):
                        # tile jt (runtime): weights of every wave, 1 / l and the LSE; published over the tile's (m, l)
                        sl = ml_base + jt * (waves * 2 * 64)
                        big = ms[0]
                        for ww in range_constexpr(1, waves):
                            big = _maxf_nn(big, ms[ww])
                        wt = [_exp2(ms[ww] - big) for ww in range_constexpr(waves)]
                        l_tot = fx.Float32(0.0)
                        for ww in range_constexpr(waves):
                            l_tot = l_tot + ls[ww] * wt[ww]
                        l_tot = _xlane4(l_tot, lambda x_, y_: x_ + y_)
                        inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
                        lse = (l_tot > fx.Float32(0.0)).select(big + fx.math.log2(l_tot), neg_inf)
                        t_j = 2 * jt + li // HG
                        row_j = t_j * HG + li % HG
                        buffer_ops.buffer_store(_bits(lse), pr, pbase + LSE0 + row_j, mask=(g == 0) & (t_j < QL))
                        for ww in range_constexpr(waves):
                            ml[sl + ww * 64 + lane] = _bits(wt[ww])
                        ml[sl + waves * 64 + lane] = _bits(inv)

                    for r0 in range_constexpr(0, NT, MR):
                        rt = list(range(r0, min(NT, r0 + MR)))
                        fx.gpu.barrier()  # the O area overlaps the V staging and the previous round's reads
                        if fx.const_expr(r0 == 0 and NT >= waves):
                            own_ml = chain_read(w)  # ahead of the O writes, which hide its latency
                        for j in rt:
                            jw = (j - r0) * waves + w
                            for dt in range_constexpr(NDT):
                                r_w = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                                r_w.store(fx.Vector(fin2[dt * NT + j], shape=4, dtype=fx.Float32).bitcast(fx.Int32))
                                fx.copy(lds_atom, r_w, fx.slice(o_lds, (None, (jw * NDT + dt) * 64 + lane)))
                        if fx.const_expr(r0 == 0):
                            for k in range_constexpr(0, NT, waves):
                                if fx.const_expr(k == 0 and NT >= waves):
                                    chain(w, *own_ml)
                                elif fx.const_expr(k + waves <= NT):
                                    chain(w + k, *chain_read(w + k))
                                else:
                                    if w + k < NT:
                                        chain(w + k, *chain_read(w + k))
                        fx.gpu.barrier()
                        for j in rt:
                            t_j = 2 * j + li // HG
                            row_j = t_j * HG + li % HG
                            j0 = (j - r0) * waves
                            sl = ml_base + j * (waves * 2 * 64)
                            wt = [_as_f32(ml[sl + ww * 64 + lane]) for ww in range_constexpr(waves)]
                            inv = _as_f32(ml[sl + waves * 64 + lane])
                            for h2 in range_constexpr(NDT // waves):
                                dt = (NDT // waves) * w + h2
                                acc = Vec.filled(4, 0.0, fx.Float32)
                                for ww in range_constexpr(waves):
                                    r_c = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                                    fx.copy(lds_atom, fx.slice(o_lds, (None, ((j0 + ww) * NDT + dt) * 64 + lane)), r_c)
                                    acc = acc + Vec(r_c.load()).bitcast(fx.Float32) * Vec.filled(4, wt[ww], fx.Float32)
                                acc = acc * Vec.filled(4, inv, fx.Float32)
                                o_off = pbase + (row_j * D + 16 * dt + 4 * g) // 2
                                buffer_ops.buffer_store(acc.to(fx.Float16).bitcast(fx.Int32), pr, o_off, mask=t_j < QL)
            else:
                # a request with fewer chunk pairs than workgroups: an empty partial
                pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i32_part_bytes)
                for j in range_constexpr(NT):
                    t_j = 2 * j + li // HG
                    buffer_ops.buffer_store(
                        _bits(neg_inf), pr, (wg * i32_hkv + kvh) * PF + LSE0 + t_j * HG + li % HG,
                        mask=(w == 0) & (g == 0) & (t_j < QL),
                    )

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_ks: fx.Int64,
        arg_part: fx.Int64,
        i32_part_bytes: fx.Int32,
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_q_s: fx.Int32,
        i32_hkv: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_head_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
    ):
        kernel(
            i32_reqs, i32_g, i32_bt_s, i32_page_b, i32_q_s, i32_head_b, arg_seq, arg_bt, arg_q, arg_cache, i32_hkv,
            f32_c, arg_ks, arg_part, i32_part_bytes,
        ).launch(grid=(i32_g, i32_hkv, 1), block=(64 * waves, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1}
    return launch
