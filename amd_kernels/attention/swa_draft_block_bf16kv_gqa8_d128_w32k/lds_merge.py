# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from vllm-project/vllm (https://github.com/vllm-project/vllm/pull/74421),
# vllm/v1/attention/ops/flydsl_kernels/gqa_dspark_hd128.py at 8622223ae0:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft-block sliding-window attention for few requests: every CU works on the step's windows (gfx950, FlyDSL).

The per-wave chunk loop (direct K / V loads two chunks ahead, V staged in wave-private LDS and read transposed by
``ds_read_tr16_b64``, the QK / PV MFMA tiling and the rescale threshold) is adapted from ``gqa_dspark_hd128`` in
vllm-project/vllm#74421.

Numerics are ``kernel.py``'s (``reference.py``): bf16 Q / K / V exact, fp32 scores, online softmax in fp32 (exp2),
P rounded to bf16, fp32 accumulation, partials merged in a fixed order, bf16 output.

Work: a problem is one (request, KV head), problem ``HKV r + h`` (``kernel.py``); every workgroup serves one problem.
The ``G`` workgroups (one per CU) are shared out in proportion to the problems' window chunks (``_balance``, computed
on device from ``seq_lens``). A workgroup's range is split into 4 contiguous runs of whole chunk pairs, one per wave;
the waves merge through LDS and leave the range's normalized O (fp32 rows) and log2-sum-exp in partial slot ``wg``;
``combine`` merges a problem's slots in workgroup order. Query columns: an MFMA tile is 16 columns = 2 positions x 8
heads (column n: position 2 j + n // 8 of tile j, head n % 8 of the KV head's); lane (n, g) holds column n, dims
16 dt + 4 g .. + 4.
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

from .kernel import kv_row

D = 128
HG = 8
NDT = D // 16
TOK_B = 2 * D * 2  # bytes per token: K then V, bf16
CH = 16  # keys per chunk
NW = 4
NS = 2  # chunks per loop step
RESCALE = 8.0  # log2 headroom before the running max is raised
M_INIT = -1.0e30
LOG2E = 1.4426950409
MAX_REQS = 64  # (request, KV head)s: one wave lane each in the work map
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}


def tiles(ql: int) -> int:
    return (ql + 1) // 2


def part_floats(ql: int) -> int:
    """fp32 per partial slot: normalized O rows ([ql][8 heads][128]) then the log2-sum-exp ([ql][8 heads])."""
    return ql * HG * (D + 1)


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


def _maxf_nn(a, b):
    nnan = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=nnan).result)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE), ``a`` low."""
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


def _balance(arg_seq, i32_probs, lane, ql, window, i32_g, hkv):
    """One problem per workgroup: per lane l (problem l) its sequence length, first window chunk, window chunk count,
    chunk-pair units, workgroup count w (in proportion to the units, at least one each, at most one per unit, ``i32_g``
    at most in all) and first workgroup."""
    seq_p = _global_i32_ptr(arg_seq)
    ok = lane < i32_probs
    s = fx.Int32(seq_p[ok.select(lane if hkv == 1 else lane // hkv, fx.Int32(0))])
    s = ok.select(s, fx.Int32(0))
    w0_tok = s - (ql + window - 1)
    fc = (w0_tok > 0).select(w0_tok, fx.Int32(0)) // CH
    nch = (s >= ql).select((s + (CH - 1)) // CH - fc, fx.Int32(0))
    units = (nch + NS - 1) // NS
    live = units > 0
    total = fx.Int32(fx.rocdl.readlane(T.i32, _scan(units, lane), 63))
    nlive = _popcount_ballot(live)
    share = ((i32_g - nlive) * units) // (total > 0).select(total, fx.Int32(1))
    w0 = live.select(share + 1, fx.Int32(0))
    w0 = (w0 < units).select(w0, units)
    end0 = _scan(w0, lane)
    left = i32_g - fx.Int32(fx.rocdl.readlane(T.i32, end0, 63))
    room = live & (w0 < units)
    bits = fx.Int64(fx.rocdl.ballot(T.i64, room))
    below = fx.Int32(fx.rocdl.mbcnt_hi(T.i32, fx.as_ir_value(fx.Int32(bits >> 32)), fx.as_ir_value(
        fx.Int32(fx.rocdl.mbcnt_lo(T.i32, fx.as_ir_value(fx.Int32(bits)), fx.as_ir_value(fx.Int32(0)))))))
    extra = (room & (below < left)).select(fx.Int32(1), fx.Int32(0))
    start = end0 - w0 + (below < left).select(below, left)
    return s, fc, nch, units, w0 + extra, start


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


def _global_load16(addr):
    ptr = _llvm.IntToPtrOp(_ir.Type.parse("!llvm.ptr<1>"), _raw(addr)).result
    return _llvm.LoadOp(T.vec(4, T.i32), ptr, alignment=16).result


def _v2(x):
    return fx.Vector.from_elements([fx.Float32(x), fx.Float32(x)], fx.Float32)


def _half(vec4, hi):
    v = fx.Vector(vec4, shape=4, dtype=fx.Float32)
    return v.shuffle(v, [2, 3] if hi else [0, 1])


def _max4(vec):
    return arith.maximumf(arith.maximumf(_raw(vec[0]), _raw(vec[1])), arith.maximumf(_raw(vec[2]), _raw(vec[3])))


def compile_main(ql: int, window: int, causal: bool, block_size: int, kv_heads: int = 1):
    """``ql`` query positions per request (1..8), ``block_size`` tokens per page (a multiple of 32), ``kv_heads`` 1 or
    2."""
    assert 1 <= ql <= 8 and block_size % 32 == 0 and window >= 1 and kv_heads in (1, 2)
    QL, W, BS, HKV = ql, window, block_size, kv_heads
    HeadB = fx.Constexpr[int] if HKV == 1 else fx.Int64  # one KV head: not a kernel argument
    CPP = BS // CH
    NT = tiles(QL)
    PF = part_floats(QL)
    LSE0 = QL * HG * D
    O_END = NDT * NT
    N_END = O_END + NT
    T_END = N_END + NT
    L_END = T_END + NT
    LOADS = 8  # 16-byte loads per chunk and lane: 4 K, 4 V
    WAVE_B = 2 * CH * D * 2  # V of two chunks in LDS per wave
    MRG_B = NW * NDT * 64 * 16 + NW * 2 * 64 * 4
    LDS_B = max(NW * WAVE_B, MRG_B)
    name = f"swa_draft_block_bf16kv_gqa8_d128_merge_r{QL}_w{W}_p{BS}" + ("_c" if causal else "")
    name += "" if HKV == 1 else "_kv2"

    @fx.struct
    class Shared:
        v: fx.Array[fx.Int8, LDS_B, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i64_head_b: HeadB,  # cache KV-head stride (bytes)
        f32_c: fx.Float32,  # sm_scale * log2(e)
        arg_seq: fx.Int64,
        arg_bt: fx.Int64,
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_part: fx.Int64,
        i32_part_bytes: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        vptr = smem.v.ptr
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        li, g = lane % 16, lane // 16
        c_scale = _raw(f32_c)
        c_pair = _v2(c_scale)
        inv_c = arith.divf(_f32(1.0), c_scale)
        neg_inf = fx.Float32(float("-inf"))

        probs = i32_reqs if HKV == 1 else i32_reqs * HKV  # ``req`` below: the workgroup's problem
        s_lane = fc_lane = nch_lane = u_lane = w_lane = st_lane = req = fx.Int32(0)
        if HKV == 1 and i32_reqs == 1:
            # one problem: _balance in closed form, min(G, units) workgroups from workgroup 0
            s_lane = fx.Int32(_global_i32_ptr(arg_seq)[0])
            w0_tok = s_lane - (QL + W - 1)
            fc_lane = (w0_tok > 0).select(w0_tok, fx.Int32(0)) // CH
            nch_lane = (s_lane >= QL).select((s_lane + (CH - 1)) // CH - fc_lane, fx.Int32(0))
            u_lane = (nch_lane + NS - 1) // NS
            w_lane = (u_lane < i32_g).select(u_lane, i32_g)
            st_lane = fx.Int32(0)
            req = (w_lane <= wg).select(fx.Int32(1), fx.Int32(0))
        else:
            s_lane, fc_lane, nch_lane, u_lane, w_lane, st_lane = _balance(arg_seq, probs, lane, QL, W, i32_g, HKV)
            # problems (padding ones included, w = 0) that end at or before this workgroup
            req = fx.Int32(
                fx.rocdl.readfirstlane(T.i32, _popcount_ballot((lane < probs) & (st_lane + w_lane <= wg)))
            )

        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_reqs * QL) * (HKV * HG * D * 2)
        )
        btr = buffer_ops.create_buffer_resource_from_addr(arg_bt, num_records_bytes=fx.Int64(0x7FFFFFF0))
        page_b = fx.Int64(i32_page_b)
        # K / V: lane (li, g) loads key li of the chunk, dims 32 ks + 8 g .. + 8
        k_lanes = [arg_cache + fx.Int64(li * TOK_B + ks * 64 + g * 16) for ks in range_constexpr(4)]
        v_lanes = [k + fx.Int64(D * 2) for k in k_lanes]
        v_lds_offs = [
            li * (D * 2) + fx.Int32(arith.xori(_raw(fx.Int32(ks * 2 + g // 2)), _raw(li & 7))) * 32 + (g & 1) * 16
            for ks in range_constexpr(4)
        ]
        lds_base = w * WAVE_B
        token_idx = lane // 4
        hd_sub_b = (lane % 4) * 8
        tr_swz = token_idx & 7

        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        o_lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, vptr), fx.make_layout(NW * NDT * 64 * 4, 1)),
            fx.make_layout(4, 1),
        )
        ml_base = NW * NDT * 64 * 4  # dwords
        ml = fx.recast_iter(fx.Int32, vptr)

        if req < probs:
            rq, kvh = (req, None) if HKV == 1 else (req // HKV, req % HKV)
            seq_len = fx.Int32(fx.rocdl.readlane(T.i32, s_lane, req))
            fc = fx.Int32(fx.rocdl.readlane(T.i32, fc_lane, req))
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
                last_chunk = fc + nch - 1
                per = ((b - a + NW - 1) // NW + NS - 1) // NS * NS
                begin = fc + a + w * per
                stop = fc + b
                begin = (begin < stop).select(begin, stop)
                end = begin + per
                end = (end < stop).select(end, stop)
                # chunks before left_end may hold keys left of a query's window, those from right_start keys right of
                # the causal edge (or past the sequence): both masked
                left = seq_len - W
                left_end = ((left > 0).select(left, fx.Int32(0)) + CH - 1) // CH
                left_end = (left_end > begin).select(left_end, begin)
                left_end = (left_end < end).select(left_end, end)
                if fx.const_expr(causal):
                    right_start = (ctx > 0).select(ctx // CH, fx.Int32(0))
                else:
                    right_start = seq_len // CH
                right_start = (right_start > left_end).select(right_start, left_end)
                right_start = (right_start < end).select(right_start, end)
                row_base = rq * i32_bt_s

                def col_tok(n):
                    t = n // HG
                    return (t < QL - 1).select(t, fx.Int32(QL - 1))

                def page_id(chunk):
                    p0 = chunk // CPP
                    p0 = (p0 < last_page).select(p0, last_page)
                    return fx.Int32(buffer_ops.buffer_load(btr, row_base + p0, vec_width=1, dtype=fx.Int32))

                def clamp(chunk):
                    return (chunk < last_chunk).select(chunk, last_chunk)

                def issue(chunk_clamped, pid):
                    base = fx.Int64(pid) * page_b + fx.Int64((chunk_clamped % CPP) * CH * TOK_B)
                    if HKV > 1:
                        base = base + fx.Int64(kvh) * i64_head_b
                    loads = [_global_load16(k_lanes[ks] + base) for ks in range_constexpr(4)]
                    loads += [_global_load16(v_lanes[ks] + base) for ks in range_constexpr(4)]
                    return loads

                def prepare(chunk, loaded, stage, masked):
                    kraw = loaded[:4]
                    vraw = loaded[4:]
                    if fx.const_expr(masked):
                        zero = fx.full(4, 0, fx.Int32)
                        keep = chunk * CH + li < seq_len
                        vraw = [
                            _raw(keep.select(fx.Vector(vraw[ks], shape=4, dtype=fx.Int32), zero))
                            for ks in range_constexpr(4)
                        ]
                    vbase = lds_base + stage * (CH * D * 2)
                    for ks in range_constexpr(4):
                        fx.ptr_store(
                            fx.Vector(vraw[ks], shape=4, dtype=fx.Int32), vptr + fx.Int64(vbase + v_lds_offs[ks])
                        )
                    return kraw, vbase

                def scores(chunk, kraw, masked):
                    accs = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(NT)]
                    for ks in range_constexpr(4):
                        ka = _raw(fx.Vector(kraw[ks], shape=4, dtype=fx.Int32).bitcast(fx.BFloat16))
                        for nt in range_constexpr(NT):
                            accs[nt] = fx.rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [ka, qf[nt * 4 + ks], accs[nt], 0, 0, 0]
                            )
                    s = []
                    for nt in range_constexpr(NT):
                        sv = fx.Vector(accs[nt], shape=4, dtype=fx.Float32)
                        if fx.const_expr(masked):
                            qpos = ctx + col_tok(li + 16 * nt)
                            elems = []
                            for j in range_constexpr(4):
                                key = chunk * CH + g * 4 + j
                                if fx.const_expr(causal):
                                    ok = (key <= qpos) & (key < seq_len) & (chunk < end) & ((qpos - key) < W)
                                else:
                                    ok = (key < seq_len) & (chunk < end) & ((qpos - key) < W) & ((key - qpos) < W)
                                elems.append(ok.select(sv[j], neg_inf))
                            sv = fx.Vector.from_elements(elems, fx.Float32)
                        s.append(sv)
                    return s

                def finish(s, vbase, o_acc, negm, thr, l_run):
                    lmax = []
                    need = None
                    for nt in range_constexpr(NT):
                        mx = _max4(s[nt])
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
                        for h2 in range_constexpr(2):
                            z = fx.Vector(
                                fmath.fma(_raw(_half(s[nt], h2)), _raw(c_pair), _raw(nm)), shape=2, dtype=fx.Float32
                            )
                            ps.extend(fx.Float32(fx.rocdl.exp2(T.f32, _raw(z[j]))) for j in range(2))
                        pv = fx.Vector.from_elements(ps, fx.Float32)
                        l_run_nt = fx.Vector(l_run[nt], shape=2, dtype=fx.Float32)
                        l_out.append(_raw(l_run_nt + (_half(pv, False) + _half(pv, True))))
                        pf.append(_raw(pv.to(fx.BFloat16).bitcast(fx.Int16)))

                    out = [_raw(x) for x in o_acc]
                    for dt in range_constexpr(NDT):
                        phys = fx.Int32(arith.xori(_raw(fx.Int32(dt)), _raw(tr_swz)))
                        addr = vbase + token_idx * (D * 2) + phys * 32 + hd_sub_b
                        vf = _rocdl.ds_read_tr16_b64(T.vec(4, T.i16), fx.to_llvm_ptr(vptr + fx.Int64(addr))).result
                        for nt in range_constexpr(NT):
                            out[dt * NT + nt] = fx.rocdl.mfma_f32_16x16x16bf16_1k(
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
                        kraw, vb = prepare(c0 + j, list(st[L_END + LOADS * j : L_END + LOADS * (j + 1)]), j % 2, masked)
                        s = scores(c0 + j, kraw, masked)
                        # the refill goes out after this slot's K is last read, so it can land in the slot's registers
                        fx.rocdl.sched_barrier(0)
                        refill.extend(issue(clamp(c0 + NS + j), pids[j]))
                        _fence()
                        o_a, n_a, t_a, l_a = finish(s, vb, o_a, n_a, t_a, l_a)
                        _fence()
                    return o_a + n_a + t_a + l_a + refill + nxt

                o0 = [_raw(fx.full(4, 0.0, fx.Float32)) for _ in range(NDT * NT)]
                n0 = [_raw(_v2(_f32(-M_INIT))) for _ in range(NT)]
                t0 = [arith.mulf(_f32(M_INIT + RESCALE), inv_c) for _ in range(NT)]
                l0 = [_raw(fx.full(2, 0.0, fx.Float32)) for _ in range(NT)]
                lead_groups = (left_end - begin + NS - 1) // NS
                lead_done = begin + lead_groups * NS
                lead_done = (lead_done < end).select(lead_done, end)
                rs2 = (right_start > lead_done).select(right_start, lead_done)
                ngroups = (rs2 - lead_done) // NS
                mid = lead_done + ngroups * NS
                tail_groups = (end - mid + NS - 1) // NS
                pid0 = [page_id(clamp(begin + j)) for j in range_constexpr(NS)]
                _fence()
                # Q before the KV: vmcnt retires in issue order, so the first chunk's wait then leaves the second
                # chunk's loads in flight
                qf = []
                for nt in range_constexpr(NT):
                    n = li + 16 * nt
                    qbase = (kv_row(rq * QL + col_tok(n), kvh) * HG + n % HG) * D
                    for ks in range_constexpr(4):
                        raw4 = buffer_ops.buffer_load(qr, (qbase + ks * 32 + g * 8) // 2, vec_width=4, dtype=fx.Int32)
                        qf.append(_raw(Vec(raw4).bitcast(fx.BFloat16)))
                _fence()
                slots0 = []
                for j in range_constexpr(NS):
                    slots0.extend(issue(clamp(begin + j), pid0[j]))
                ids0 = [_raw(page_id(clamp(begin + NS + j))) for j in range_constexpr(NS)]
                _fence()
                # the partials' arguments are needed from here on (not preloaded)
                pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i32_part_bytes)
                # the problem's slot range for the combine, after the slots (workgroup idx 0 always has chunks)
                buffer_ops.buffer_store(
                    (lane == 0).select(st_r, wr), pr, i32_g * PF + req * 2 + lane,
                    mask=(idx == 0) & (w == 0) & (lane < 2),
                )

                init = o0 + n0 + t0 + l0 + slots0 + ids0

                for gi, st in range(0, lead_groups, 1, init=init):  # type: ignore[call-overload]
                    c0 = begin + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                    fin0 = yield group_step(c0, st, True)
                for gi, st in range(0, ngroups, 1, init=list(fin0)):  # type: ignore[call-overload]
                    c0 = lead_done + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                    fin1 = yield group_step(c0, st, False)
                for gi, st in range(0, tail_groups, 1, init=list(fin1)):  # type: ignore[call-overload]
                    c0 = mid + fx.Int32(arith.index_cast(T.i32, _raw(gi))) * NS
                    fin2 = yield group_step(c0, st, True)

                # merge the waves through LDS, tile by tile; wave w merges d-tiles 2 w, 2 w + 1
                pbase = wg * PF
                for j in range_constexpr(NT):
                    t_j = 2 * j + li // HG
                    row_j = t_j * HG + li % HG
                    fx.gpu.barrier()
                    m_w = fx.Float32(fx.Vector(fin2[O_END + j], shape=2, dtype=fx.Float32)[0]) * fx.Float32(-1.0)
                    l2 = fx.Vector(fin2[T_END + j], shape=2, dtype=fx.Float32)
                    ml[ml_base + (w * 2) * 64 + lane] = _bits(m_w)
                    ml[ml_base + (w * 2 + 1) * 64 + lane] = _bits(l2[0] + l2[1])
                    for dt in range_constexpr(NDT):
                        r_w = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        r_w.store(fx.Vector(fin2[dt * NT + j], shape=4, dtype=fx.Float32).bitcast(fx.Int32))
                        fx.copy(lds_atom, r_w, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane)))
                    fx.gpu.barrier()
                    ms = [_as_f32(ml[ml_base + (ww * 2) * 64 + lane]) for ww in range_constexpr(NW)]
                    big = ms[0]
                    for ww in range_constexpr(1, NW):
                        big = _maxf_nn(big, ms[ww])
                    wt = [_exp2(ms[ww] - big) for ww in range_constexpr(NW)]
                    l_tot = fx.Float32(0.0)
                    for ww in range_constexpr(NW):
                        l_tot = l_tot + _as_f32(ml[ml_base + (ww * 2 + 1) * 64 + lane]) * wt[ww]
                    l_tot = _xlane4(l_tot, lambda x_, y_: x_ + y_)
                    inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
                    for h2 in range_constexpr(2):
                        dt = 2 * w + h2
                        acc = Vec.filled(4, 0.0, fx.Float32)
                        for ww in range_constexpr(NW):
                            r_c = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            fx.copy(lds_atom, fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)), r_c)
                            acc = acc + Vec(r_c.load()).bitcast(fx.Float32) * Vec.filled(4, wt[ww], fx.Float32)
                        acc = acc * Vec.filled(4, inv, fx.Float32)
                        buffer_ops.buffer_store(
                            acc.bitcast(fx.Int32), pr, pbase + row_j * D + 16 * dt + 4 * g, mask=t_j < QL
                        )
                    lse = (l_tot > fx.Float32(0.0)).select(big + fx.math.log2(l_tot), neg_inf)
                    buffer_ops.buffer_store(_bits(lse), pr, pbase + LSE0 + row_j, mask=(w == 0) & (g == 0) & (t_j < QL))
            else:
                # a problem with fewer chunk pairs than workgroups: an empty partial
                pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i32_part_bytes)
                for j in range_constexpr(NT):
                    t_j = 2 * j + li // HG
                    buffer_ops.buffer_store(
                        _bits(neg_inf), pr, wg * PF + LSE0 + t_j * HG + li % HG, mask=(w == 0) & (g == 0) & (t_j < QL)
                    )

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_part: fx.Int64,
        i32_part_bytes: fx.Int32,
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
        i64_head_b: HeadB = 0,
    ):
        kernel(i32_reqs, i32_g, i32_bt_s, i32_page_b, i64_head_b, f32_c, arg_seq, arg_bt, arg_q, arg_cache, arg_part,
               i32_part_bytes).launch(grid=(i32_g, 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1 if HKV == 1 else (1, 1)}  # as in kernel.py
    return launch


def compile_combine(ql: int, heads: int, loads: int, kv_heads: int = 1):
    """Merge of ``compile_main``'s partials: a workgroup per (problem, query position, ``heads`` heads); thread (head,
    group s, quad q) loads head dims 4 q .. 4 q + 3 of every ``8 / heads``-th slot from s, ``loads`` slots at a time,
    merges them in fp32 and a head's groups merge through LDS in group order; bf16 output rows."""
    assert HG % heads == 0
    QL, HW, U, HKV = ql, heads, loads, kv_heads
    THREADS = 256
    GR = THREADS // (32 * HW)
    PF = part_floats(QL)
    LSE0 = QL * HG * D
    name = f"swa_draft_block_bf16kv_gqa8_d128_merge_combine_r{QL}_h{HW}_u{U}"
    name += "" if HKV == 1 else "_kv2"

    @fx.struct
    class Shared:
        acc: fx.Array[fx.Float32, THREADS * 6, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(i32_reqs: fx.Int32, i32_g: fx.Int32, arg_seq: fx.Int64, arg_part: fx.Int64, i32_part_bytes: fx.Int32,
               arg_out: fx.Int64):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        sh = smem.acc.ptr
        tx = fx.thread_idx.x
        hl = tx // (32 * GR)
        sg = (tx // 32) % GR
        dq = tx % 32
        bx = fx.block_idx.x
        req = bx // (QL * (HG // HW))
        rq, kvh = (req, None) if HKV == 1 else (req // HKV, req % HKV)  # ``req``: the problem
        t = (bx // (HG // HW)) % QL
        row = t * HG + (bx % (HG // HW)) * HW + hl
        seq = fx.Int32(_global_i32_ptr(arg_seq)[rq])
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i32_part_bytes)
        meta = i32_g * PF + req * 2
        st = fx.Int32(buffer_ops.buffer_load(pr, meta, vec_width=1, dtype=fx.Int32))
        cnt = fx.Int32(buffer_ops.buffer_load(pr, meta + 1, vec_width=1, dtype=fx.Int32))
        st = fx.Int32(fx.rocdl.readfirstlane(T.i32, st))
        cnt = fx.Int32(fx.rocdl.readfirstlane(T.i32, cnt))
        if seq >= QL:
            init = [neg_inf, fx.Float32(0.0), zero4]
            steps = (cnt + (GR * U - 1)) // (GR * U)
            res = init
            for it, stt in range(fx.Index(0), fx.Index(steps), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
                m = fx.Float32(stt[0])
                lsum = fx.Float32(stt[1])
                acc = Vec(stt[2])
                base = fx.Int32(it) * (GR * U) + sg
                oks = [base + GR * i < cnt for i in range_constexpr(U)]
                slots = [(st + oks[i].select(base + GR * i, fx.Int32(0))) * PF for i in range_constexpr(U)]
                lses = [
                    _as_f32(buffer_ops.buffer_load(pr, sl + LSE0 + row, vec_width=1, dtype=fx.Int32)) for sl in slots
                ]
                os_ = [
                    Vec(buffer_ops.buffer_load(pr, sl + row * D + 4 * dq, vec_width=4, dtype=fx.Int32))
                    .bitcast(fx.Float32)
                    for sl in slots
                ]
                lses = [ok.select(x, neg_inf) for ok, x in zip(oks, lses)]
                mn = m
                for x in lses:
                    mn = _maxf_nn(mn, x)
                mu = (mn == neg_inf).select(fx.Float32(0.0), mn)
                al = _exp2(m - mu)
                acc = acc * Vec.filled(4, al, fx.Float32)
                lsum = lsum * al
                for i in range_constexpr(U):
                    live = lses[i] > neg_inf
                    wgt = live.select(_exp2(lses[i] - mu), fx.Float32(0.0))
                    o_i = Vec.from_elements([live.select(os_[i][e], fx.Float32(0.0)) for e in range_constexpr(4)],
                                            fx.Float32)
                    acc = acc + o_i * Vec.filled(4, wgt, fx.Float32)
                    lsum = lsum + wgt
                res = yield [fx.as_ir_value(mn), fx.as_ir_value(lsum), fx.as_ir_value(acc)]
            hbase = hl * GR * 6 * 32
            base = hbase + (sg * 6) * 32 + dq
            sh[base] = fx.Float32(res[0])
            sh[base + 32] = fx.Float32(res[1])
            a = Vec(res[2])
            for e in range_constexpr(4):
                sh[base + (2 + e) * 32] = a[e]
            fx.gpu.barrier()
            if sg == 0:
                ms = [fx.Float32(sh[hbase + (gg * 6) * 32 + dq]) for gg in range_constexpr(GR)]
                big = ms[0]
                for gg in range_constexpr(1, GR):
                    big = _maxf_nn(big, ms[gg])
                big = (big == neg_inf).select(fx.Float32(0.0), big)
                wts = [_exp2(ms[gg] - big) for gg in range_constexpr(GR)]
                lt = fx.Float32(0.0)
                for gg in range_constexpr(GR):
                    lt = lt + fx.Float32(sh[hbase + (gg * 6 + 1) * 32 + dq]) * wts[gg]
                inv = (lt > fx.Float32(0.0)).select(fx.Float32(1.0) / lt, fx.Float32(0.0))
                o = []
                for e in range_constexpr(4):
                    x = fx.Float32(0.0)
                    for gg in range_constexpr(GR):
                        x = x + fx.Float32(sh[hbase + (gg * 6 + 2 + e) * 32 + dq]) * wts[gg]
                    o.append(x * inv)
                outr = buffer_ops.create_buffer_resource_from_addr(
                    arg_out, num_records_bytes=fx.Int64(i32_reqs * QL) * (HKV * HG * D * 2)
                )
                orow = (kv_row(rq * QL + t, kvh) * HG + row % HG) * D
                o2 = Vec.from_elements([_pk_bf16(o[0], o[1]), _pk_bf16(o[2], o[3])], fx.Int32)
                buffer_ops.buffer_store(o2, outr, (orow + 4 * dq) // 2)

    @flyc.jit
    def launch(arg_seq: fx.Int64, arg_part: fx.Int64, i32_part_bytes: fx.Int32, arg_out: fx.Int64, i32_reqs: fx.Int32,
               i32_g: fx.Int32, stream: fx.Stream):
        kernel(i32_reqs, i32_g, arg_seq, arg_part, i32_part_bytes, arg_out).launch(
            grid=(i32_reqs * (HKV * QL * (HG // HW)), 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = dict(PRELOAD_HINTS)
    return launch
