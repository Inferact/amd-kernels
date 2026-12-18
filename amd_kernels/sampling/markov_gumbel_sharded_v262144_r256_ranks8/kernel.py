# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One Markov draft step of the Ergo DSpark draft over 8 vocabulary shards (one launch per step, 8 ranks).

256 workgroups of four waves, one per CU, all resident; workgroup b owns the 128 columns [128 b, 128 b + 128) of this
rank's 32768. Per 16-column group (two per wave) the MFMA (16x16x32 bf16) takes the ``w2`` shard rows straight from
global memory as its first operand (a lane loads 16 contiguous bytes of one row) and the ``w1`` rows of the previous
tokens as its second (16 requests per fragment), K = 256 in eight steps; a lane then owns four consecutive columns of
one request: the fp32 sum is rounded to bf16 (the GEMV output), added to the base logits with one bf16 rounding,
stored into the draft-logits cache shard, divided by T, noised (vLLM's murmur3 Gumbel draw) and folded into the lane's
maximum (first column on ties). A workgroup folds its columns per request and publishes one (value, column, tag)
record per request with agent-scope stores (the XCDs' L2s are not coherent); workgroup 0 polls the 256 records of
every request (the tag is the call's epoch), folds them to the shard's winner, trades it with the 7 peers (epoch-tagged
words into the peer's block, polled in its own block: the ``ll`` hand-off of ``collectives/handshake_ranks8``) and
writes the request's draft token, which the next step's launch reads as ``prev``. ``compile_markov_chain`` (the
served path) runs the k steps in one persistent launch: the ``w2`` fragments stay in registers, workgroup 0 publishes
each step's tokens as agent-scope (token, tag) words and every workgroup polls them before its next step. The 256
workgroups must be co-resident (workgroup 0 waits for the others).
"""

import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.common.rank8_signal import SYS, WORLD, flag_load, spin_until
from amd_kernels.warm_up import launcher
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .reference import RANK, V, VS

F, I, I64 = fx.Float32, fx.Int32, fx.Int64
NWG = 256
NW = 4
NT = NW * 64
COLS = VS // NWG  # 128 columns of a workgroup
GPW = COLS // 16 // NW  # 2 groups of a wave
KSTEPS = RANK // 32
SC1 = 0x10  # agent-scope (cross-XCD) stores / loads
NMAX = 32
REC_OFF = 0  # [NWG, NMAX, 4] int32 records (value, column, tag, pad)
WORKSPACE_BYTES = NWG * NMAX * 16
EX_ROW = 16  # bytes of a request's exchange entry: (value, tag, column, tag)
BLOCK_BYTES = 2 * WORLD * NMAX * EX_ROW
NEG_INF_BITS = -8388608
BIG = 1 << 30
LARGE = 0x7FFFFFF0
_C = [float(struct.unpack("<f", struct.pack("<f", 1.0 / k))[0]) for k in range(1, 9)]


def _fbits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


LN2 = _fbits(0x3F317218)


def _i32(x):
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def _lshr(x, s):
    return (x >> s) & ((1 << (32 - s)) - 1)


def _rotl(x, s):
    return (x << s) | _lshr(x, 32 - s)


def _mix(h, key):
    key = key * _i32(0xCC9E2D51)
    key = _rotl(key, 15)
    key = key * _i32(0x1B873593)
    h = h ^ key
    h = _rotl(h, 13)
    return (h << 2) + h + _i32(0xE6546B64)


def _log(x):
    return fx.math.log2(x, fastmath=fx.FastMathFlags.afn) * F(LN2)


def _log1p_neg(v):
    p = F(_C[7])
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = fx.math.fma(v, p, F(_C[k - 1]))
    series = (v * F(-1.0)) * p
    one_m = F(1.0) - v
    direct = _log((one_m > F(5.960464477539063e-08)).select(one_m, F(5.960464477539063e-08)))
    return (v < F(0.25)).select(series, direct)


def _noise(h0, col):
    k = _rotl(col * _i32(0xCC9E2D51), 15) * _i32(0x1B873593)
    h = _rotl(h0 ^ k, 13)
    r = (h << 2) + h + _i32(0xE6546B64)
    r = r ^ 16
    r = r ^ _lshr(r, 16)
    r = r * _i32(0x85EBCA6B)
    r = r ^ _lshr(r, 13)
    r = r * _i32(0xC2B2AE35)
    r = r ^ _lshr(r, 16)
    u = _lshr(r, 16).to(F) * F(1.52587890625e-05) + ((r & 0xFFFF).to(F) + F(0.5)) * F(2.3283064365386963e-10)
    return _log(_log1p_neg(u) * F(-1.0)) * F(-1.0)


def _dpp(src, ctrl, old=None, bank_mask=0xF):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    full = old is None and bank_mask == 0xF
    return I(_rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(src), ctrl, 0xF, bank_mask, full))


def _swap(op, v):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(v), fx.as_ir_value(v), False, False)
    return I(_llvm.extractvalue(T.i32, res, [0])), I(_llvm.extractvalue(T.i32, res, [1]))


def _xor_lane(v, m, lane):
    if m == 1:
        return _dpp(v, 0xB1)
    if m == 2:
        return _dpp(v, 0x4E)
    if m == 4:
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)
    if m == 8:
        return _dpp(v, 0x128)
    a, b = _swap(_rocdl_ops.permlane16_swap if m == 16 else _rocdl_ops.permlane32_swap, v)
    return ((lane & m) != 0).select(a, b)


def _xor_lane_any(v, m, lane):
    return _xor_lane(v.bitcast(I), m, lane).bitcast(F) if v.dtype == F else _xor_lane(v, m, lane)


def _comb(v1, i1, v2, i2):
    keep = (v1 > v2) | ((v1 == v2) & (i1 < i2))
    return keep.select(v1, v2), keep.select(i1, i2)


def _bf16_round(x):
    """fp32 -> bf16 (round to nearest even) -> fp32."""
    return x.to(fx.BFloat16).to(F)


def _unpack(w, k):
    return ((w << 16) if k == 0 else (w & -65536)).bitcast(F)


def _rsrc(addr, nbytes=LARGE):
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _uni(v):
    return I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))


@launcher
def compile_markov_step(mf: int):
    """One draft step for up to 16 ``mf`` requests."""
    NR = 16 * mf

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, NW * NR * 2 + 8]

    @flyc.kernel(name=f"markov_gumbel_sharded_v262144_r256_ranks8_n{NR}", known_block_size=[NT, 1, 1])
    def kernel(arg_base: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_prev: fx.Int64, i32_prev_stride: fx.Int32,
               arg_idx: fx.Int64, arg_pos: fx.Int64, arg_temp: fx.Int64, arg_seed: fx.Int64, arg_cache: fx.Int64,
               arg_out: fx.Int64, arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_n: fx.Int32, i32_k: fx.Int32,
               i32_step: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64):
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = _uni(tx // 64)
        l16 = lane % 16
        g = lane // 16
        rot = [p0, p1, p2, p3, p4, p5, p6, p7]
        ctr = _rsrc(arg_ctr, 64)
        e = _uni(I(buffer_ops.buffer_load(ctr, 0, vec_width=1, dtype=I, cache_modifier=SC1))) + 1
        prev_r, idx_r, pos_r = _rsrc(arg_prev), _rsrc(arg_idx), _rsrc(arg_pos)
        temp_r, seed_r = _rsrc(arg_temp), _rsrc(arg_seed)
        w1_r = _rsrc(arg_w1, V * RANK * 2)
        w2_r = _rsrc(arg_w2, VS * RANK * 2)
        base_r, cache_r, ws_r = _rsrc(arg_base), _rsrc(arg_cache), _rsrc(arg_ws, WORKSPACE_BYTES)

        # per fragment f: this lane's request (row) and its replicated per-request values
        rows, oks, slots, temps, h0s, ef = [], [], [], [], [], []
        for f in range_constexpr(mf):
            row = f * 16 + l16
            ok = row < i32_n
            rowc = ok.select(row, I(0))
            tokv = Vec(buffer_ops.buffer_load(prev_r, rowc * i32_prev_stride * 2, vec_width=2, dtype=I))
            tok = I(tokv[0])
            slot = I(buffer_ops.buffer_load(idx_r, rowc, vec_width=1, dtype=I))
            temp = I(buffer_ops.buffer_load(temp_r, slot, vec_width=1, dtype=I)).bitcast(F)
            sd = Vec(buffer_ops.buffer_load(seed_r, slot * 2, vec_width=2, dtype=I))
            pv = Vec(buffer_ops.buffer_load(pos_r, (rowc * i32_k + i32_step) * 2, vec_width=2, dtype=I))
            h0 = _mix(_mix(_mix(I(0), I(sd[0])), I(sd[1]) ^ i32_step), I(pv[0]) - 1 + (1 << 30))
            rows.append(row)
            oks.append(ok)
            slots.append(slot)
            temps.append(temp)
            h0s.append(h0)
            ef.append([Vec(buffer_ops.buffer_load(w1_r, (tok * RANK + kk * 32 + g * 8) // 2, vec_width=4, dtype=I))
                       .bitcast(fx.BFloat16) for kk in range_constexpr(KSTEPS)])

        col0 = wg * COLS + wave * (GPW * 16)
        acc = [[Vec.filled(4, 0.0, F) for _ in range_constexpr(mf)] for _ in range_constexpr(GPW)]
        for i in range_constexpr(GPW):
            c = col0 + i * 16 + l16
            wf = [Vec(buffer_ops.buffer_load(w2_r, (c * RANK + kk * 32 + g * 8) // 2, vec_width=4, dtype=I))
                  .bitcast(fx.BFloat16) for kk in range_constexpr(KSTEPS)]
            for f in range_constexpr(mf):
                for kk in range_constexpr(KSTEPS):
                    acc[i][f] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                        Vec.make_type(4, F), [wf[kk], ef[f][kk], acc[i][f], 0, 0, 0]))

        gcol0 = i32_rank * VS
        for f in range_constexpr(mf):
            row, ok, slot, temp, h0 = rows[f], oks[f], slots[f], temps[f], h0s[f]
            rowc = ok.select(row, I(0))
            noised = temp != F(0.0)
            tdiv = noised.select(temp, F(1.0))
            bv, bi = F(float("-inf")), I(BIG)
            for i in range_constexpr(GPW):
                c = col0 + i * 16 + g * 4
                bw = Vec(buffer_ops.buffer_load(base_r, ((rowc * i32_k + i32_step) * VS + c) // 2, vec_width=2,
                                                dtype=I))
                ys = []
                for j in range_constexpr(4):
                    bias = _bf16_round(F(acc[i][f][j]))
                    ys.append(_bf16_round(_unpack(I(bw[j // 2]), j % 2) + bias))
                packed = [((ys[0].bitcast(I) >> 16) & 0xFFFF) | (ys[1].bitcast(I) & -65536),
                          ((ys[2].bitcast(I) >> 16) & 0xFFFF) | (ys[3].bitcast(I) & -65536)]
                buffer_ops.buffer_store(Vec.from_elements(packed, I), cache_r,
                                        ((slot * i32_k + i32_step) * VS + c) // 2, mask=ok & (slot >= 0))
                for j in range_constexpr(4):
                    gc = gcol0 + c + j
                    val = noised.select(ys[j] / tdiv + _noise(h0, gc), ys[j])
                    better = val > bv
                    bv = better.select(val, bv)
                    bi = better.select(gc, bi)
            for m in (16, 32):
                bv, bi = _comb(bv, bi, _xor_lane_any(bv, m, lane), _xor_lane(bi, m, lane))
            if lane < 16:
                smem.red.ptr[(wave * NR + f * 16 + lane) * 2] = bv.bitcast(I)
                smem.red.ptr[(wave * NR + f * 16 + lane) * 2 + 1] = bi
        fx.gpu.barrier()
        if tx < NR:
            v, ix = I(smem.red.ptr[tx * 2]).bitcast(F), I(smem.red.ptr[tx * 2 + 1])
            for w_ in range_constexpr(1, NW):
                v, ix = _comb(v, ix, I(smem.red.ptr[(w_ * NR + tx) * 2]).bitcast(F),
                              I(smem.red.ptr[(w_ * NR + tx) * 2 + 1]))
            buffer_ops.buffer_store(Vec.from_elements([v.bitcast(I), ix, e, I(0)], I), ws_r,
                                    (REC_OFF // 4) + (wg * NMAX + tx) * 4, mask=tx < i32_n, cache_modifier=SC1)
        if wg == 0:
            fx.gpu.barrier()
            # thread t polls the records of workgroup t for every request (one 16-byte load each)
            def poll():
                els = []
                for r_ in range_constexpr(NR):
                    rv = Vec(buffer_ops.buffer_load(ws_r, (REC_OFF // 4) + (tx * NMAX + r_) * 4, vec_width=4,
                                                    dtype=I, cache_modifier=SC1))
                    els += [I(rv[0]), I(rv[1]), I(rv[2])]
                return Vec.from_elements(els, I)

            def missing(rv):
                m_ = I(0)
                for r_ in range_constexpr(NR):
                    m_ = m_ | ((r_ < i32_n) & (I(rv[3 * r_ + 2]) != e)).select(I(1), I(0))
                return m_

            rv = poll()
            mm = missing(rv)
            while mm != 0:
                _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                rv = poll()
                mm = missing(rv)
            for r_ in range_constexpr(NR):
                v, ix = I(rv[3 * r_]).bitcast(F), I(rv[3 * r_ + 1])
                for m in (1, 2, 4, 8, 16, 32):
                    v, ix = _comb(v, ix, _xor_lane_any(v, m, lane), _xor_lane(ix, m, lane))
                if lane == 0:
                    smem.red.ptr[(wave * NR + r_) * 2] = v.bitcast(I)
                    smem.red.ptr[(wave * NR + r_) * 2 + 1] = ix
            fx.gpu.barrier()
            if tx < 64:
                rr = (lane < i32_n).select(lane, I(0))
                v, ix = I(smem.red.ptr[(lane % NR) * 2]).bitcast(F), I(smem.red.ptr[(lane % NR) * 2 + 1])
                for w_ in range_constexpr(1, NW):
                    v, ix = _comb(v, ix, I(smem.red.ptr[(w_ * NR + lane % NR) * 2]).bitcast(F),
                                  I(smem.red.ptr[(w_ * NR + lane % NR) * 2 + 1]))
                par = e & 1
                send_off = I64(((par * WORLD + i32_rank) * NMAX) * EX_ROW)
                for d in range_constexpr(1, WORLD):
                    dr = _rsrc(rot[d] + send_off, NMAX * EX_ROW)
                    buffer_ops.buffer_store(Vec.from_elements([v.bitcast(I), e, ix, e], I), dr, lane * 4,
                                            mask=lane < i32_n, cache_modifier=SYS)
                for d in range_constexpr(1, WORLD):
                    src = (i32_rank + d) & 7
                    word = rot[0] + I64(((par * WORLD + src) * NMAX + rr) * EX_ROW)
                    spin_until(word + I64(4), e)
                    spin_until(word + I64(12), e)
                    pv_ = flag_load(word).bitcast(F)
                    pi_ = flag_load(word + I64(8))
                    v, ix = _comb(v, ix, pv_, pi_)
                outr = _rsrc(arg_out)
                buffer_ops.buffer_store(Vec.from_elements([ix, I(0)], I), outr, (rr * i32_k + i32_step) * 2,
                                        mask=lane < i32_n)
                buffer_ops.buffer_store(e, ctr, 0, mask=tx == 0, cache_modifier=SC1)

    @flyc.jit
    def launch(arg_base: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_prev: fx.Int64, i32_prev_stride: fx.Int32,
               arg_idx: fx.Int64, arg_pos: fx.Int64, arg_temp: fx.Int64, arg_seed: fx.Int64, arg_cache: fx.Int64,
               arg_out: fx.Int64, arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_n: fx.Int32, i32_k: fx.Int32,
               i32_step: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64, stream: fx.Stream):
        kernel(arg_base, arg_w1, arg_w2, arg_prev, i32_prev_stride, arg_idx, arg_pos, arg_temp, arg_seed, arg_cache,
               arg_out, arg_ws, arg_ctr, i32_n, i32_k, i32_step, i32_rank, p0, p1, p2, p3, p4, p5, p6, p7).launch(
            grid=(NWG, 1, 1), block=(NT, 1, 1), stream=stream)

    return launch


RES_OFF = WORKSPACE_BYTES  # [NMAX, 4] int32 published step results (token, tag)
CHAIN_WORKSPACE_BYTES = WORKSPACE_BYTES + NMAX * 16


@launcher
def compile_markov_chain(mf: int, k: int):
    """All k draft steps in one persistent launch (the 256 workgroups resident): the ``w2`` fragments stay in
    registers across the steps; workgroup 0 publishes each step's tokens (agent-scope (token, tag) words) and every
    workgroup polls them before the next step."""
    NR = 16 * mf

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, NW * NR * 2 + 8]

    @flyc.kernel(name=f"markov_gumbel_sharded_chain_v262144_r256_ranks8_n{NR}_k{k}", known_block_size=[NT, 1, 1])
    def kernel(arg_base: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_anchor: fx.Int64, arg_idx: fx.Int64,
               arg_pos: fx.Int64, arg_temp: fx.Int64, arg_seed: fx.Int64, arg_cache: fx.Int64, arg_out: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_n: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64,
               p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64):
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = _uni(tx // 64)
        l16 = lane % 16
        g = lane // 16
        rot = [p0, p1, p2, p3, p4, p5, p6, p7]
        ctr = _rsrc(arg_ctr, 64)
        base_tag = _uni(I(buffer_ops.buffer_load(ctr, 0, vec_width=1, dtype=I, cache_modifier=SC1)))
        anc_r, idx_r, pos_r = _rsrc(arg_anchor), _rsrc(arg_idx), _rsrc(arg_pos)
        temp_r, seed_r = _rsrc(arg_temp), _rsrc(arg_seed)
        w1_r = _rsrc(arg_w1, V * RANK * 2)
        w2_r = _rsrc(arg_w2, VS * RANK * 2)
        base_r, cache_r = _rsrc(arg_base), _rsrc(arg_cache)
        ws_r = _rsrc(arg_ws, CHAIN_WORKSPACE_BYTES)
        outr = _rsrc(arg_out)
        col0 = wg * COLS + wave * (GPW * 16)
        gcol0 = i32_rank * VS
        wf = [[Vec(buffer_ops.buffer_load(w2_r, ((col0 + i * 16 + l16) * RANK + kk * 32 + g * 8) // 2, vec_width=4,
                                          dtype=I)).bitcast(fx.BFloat16) for kk in range_constexpr(KSTEPS)]
              for i in range_constexpr(GPW)]
        rows, oks, rowcs, slots, temps, seeds = [], [], [], [], [], []
        for f in range_constexpr(mf):
            row = f * 16 + l16
            ok = row < i32_n
            rowc = ok.select(row, I(0))
            slot = I(buffer_ops.buffer_load(idx_r, rowc, vec_width=1, dtype=I))
            rows.append(row)
            oks.append(ok)
            rowcs.append(rowc)
            slots.append(slot)
            temps.append(I(buffer_ops.buffer_load(temp_r, slot, vec_width=1, dtype=I)).bitcast(F))
            seeds.append(Vec(buffer_ops.buffer_load(seed_r, slot * 2, vec_width=2, dtype=I)))
        toks = [I(Vec(buffer_ops.buffer_load(anc_r, rowcs[f] * 2, vec_width=2, dtype=I))[0]) for f in range_constexpr(mf)]

        for s in range_constexpr(k):
            tag = base_tag + (s + 1)
            bws = [[Vec(buffer_ops.buffer_load(base_r, ((rowcs[f] * k + s) * VS + col0 + i * 16 + g * 4) // 2,
                                               vec_width=2, dtype=I)) for i in range_constexpr(GPW)]
                   for f in range_constexpr(mf)]
            pvs = [Vec(buffer_ops.buffer_load(pos_r, (rowcs[f] * k + s) * 2, vec_width=2, dtype=I))
                   for f in range_constexpr(mf)]
            if s > 0:
                for f in range_constexpr(mf):
                    rw = Vec(buffer_ops.buffer_load(ws_r, (RES_OFF // 4) + rowcs[f] * 4, vec_width=2, dtype=I,
                                                    cache_modifier=SC1))
                    tk_, tg_ = I(rw[0]), I(rw[1])
                    while tg_ != base_tag + s:
                        _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                        rw = Vec(buffer_ops.buffer_load(ws_r, (RES_OFF // 4) + rowcs[f] * 4, vec_width=2, dtype=I,
                                                        cache_modifier=SC1))
                        tk_, tg_ = I(rw[0]), I(rw[1])
                    toks[f] = tk_
            acc = [[Vec.filled(4, 0.0, F) for _ in range_constexpr(mf)] for _ in range_constexpr(GPW)]
            for f in range_constexpr(mf):
                ef = [Vec(buffer_ops.buffer_load(w1_r, (toks[f] * RANK + kk * 32 + g * 8) // 2, vec_width=4,
                                                 dtype=I)).bitcast(fx.BFloat16) for kk in range_constexpr(KSTEPS)]
                for i in range_constexpr(GPW):
                    for kk in range_constexpr(KSTEPS):
                        acc[i][f] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, F), [wf[i][kk], ef[kk], acc[i][f], 0, 0, 0]))
            for f in range_constexpr(mf):
                ok, slot, temp, sd = oks[f], slots[f], temps[f], seeds[f]
                h0 = _mix(_mix(_mix(I(0), I(sd[0])), I(sd[1]) ^ s), I(pvs[f][0]) - 1 + (1 << 30))
                noised = temp != F(0.0)
                tdiv = noised.select(temp, F(1.0))
                bv, bi = F(float("-inf")), I(BIG)
                for i in range_constexpr(GPW):
                    c = col0 + i * 16 + g * 4
                    bw = bws[f][i]
                    ys = []
                    for j in range_constexpr(4):
                        bias = _bf16_round(F(acc[i][f][j]))
                        ys.append(_bf16_round(_unpack(I(bw[j // 2]), j % 2) + bias))
                    packed = [((ys[0].bitcast(I) >> 16) & 0xFFFF) | (ys[1].bitcast(I) & -65536),
                              ((ys[2].bitcast(I) >> 16) & 0xFFFF) | (ys[3].bitcast(I) & -65536)]
                    buffer_ops.buffer_store(Vec.from_elements(packed, I), cache_r, ((slot * k + s) * VS + c) // 2,
                                            mask=ok & (slot >= 0))
                    for j in range_constexpr(4):
                        gc = gcol0 + c + j
                        val = noised.select(ys[j] / tdiv + _noise(h0, gc), ys[j])
                        better = val > bv
                        bv = better.select(val, bv)
                        bi = better.select(gc, bi)
                for m in (16, 32):
                    bv, bi = _comb(bv, bi, _xor_lane_any(bv, m, lane), _xor_lane(bi, m, lane))
                if lane < 16:
                    smem.red.ptr[(wave * NR + f * 16 + lane) * 2] = bv.bitcast(I)
                    smem.red.ptr[(wave * NR + f * 16 + lane) * 2 + 1] = bi
            fx.gpu.barrier()
            if tx < NR:
                v, ix = I(smem.red.ptr[tx * 2]).bitcast(F), I(smem.red.ptr[tx * 2 + 1])
                for w_ in range_constexpr(1, NW):
                    v, ix = _comb(v, ix, I(smem.red.ptr[(w_ * NR + tx) * 2]).bitcast(F),
                                  I(smem.red.ptr[(w_ * NR + tx) * 2 + 1]))
                buffer_ops.buffer_store(Vec.from_elements([v.bitcast(I), ix, tag, I(0)], I), ws_r,
                                        (REC_OFF // 4) + (wg * NMAX + tx) * 4, mask=tx < i32_n, cache_modifier=SC1)
            fx.gpu.barrier()
            if wg == 0:
                els = []
                for r_ in range_constexpr(NR):
                    rv = Vec(buffer_ops.buffer_load(ws_r, (REC_OFF // 4) + (tx * NMAX + r_) * 4, vec_width=4,
                                                    dtype=I, cache_modifier=SC1))
                    els += [I(rv[0]), I(rv[1]), I(rv[2])]
                rvv = Vec.from_elements(els, I)
                mm = I(0)
                for r_ in range_constexpr(NR):
                    mm = mm | ((r_ < i32_n) & (I(rvv[3 * r_ + 2]) != tag)).select(I(1), I(0))
                while mm != 0:
                    _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                    els = []
                    for r_ in range_constexpr(NR):
                        rv = Vec(buffer_ops.buffer_load(ws_r, (REC_OFF // 4) + (tx * NMAX + r_) * 4, vec_width=4,
                                                        dtype=I, cache_modifier=SC1))
                        els += [I(rv[0]), I(rv[1]), I(rv[2])]
                    rvv = Vec.from_elements(els, I)
                    mm = I(0)
                    for r_ in range_constexpr(NR):
                        mm = mm | ((r_ < i32_n) & (I(rvv[3 * r_ + 2]) != tag)).select(I(1), I(0))
                for r_ in range_constexpr(NR):
                    v, ix = I(rvv[3 * r_]).bitcast(F), I(rvv[3 * r_ + 1])
                    for m in (1, 2, 4, 8, 16, 32):
                        v, ix = _comb(v, ix, _xor_lane_any(v, m, lane), _xor_lane(ix, m, lane))
                    if lane == 0:
                        smem.red.ptr[(wave * NR + r_) * 2] = v.bitcast(I)
                        smem.red.ptr[(wave * NR + r_) * 2 + 1] = ix
                fx.gpu.barrier()
                if tx < 64:
                    rr = (lane < i32_n).select(lane, I(0))
                    v, ix = I(smem.red.ptr[(lane % NR) * 2]).bitcast(F), I(smem.red.ptr[(lane % NR) * 2 + 1])
                    for w_ in range_constexpr(1, NW):
                        v, ix = _comb(v, ix, I(smem.red.ptr[(w_ * NR + lane % NR) * 2]).bitcast(F),
                                      I(smem.red.ptr[(w_ * NR + lane % NR) * 2 + 1]))
                    par = tag & 1
                    send_off = I64(((par * WORLD + i32_rank) * NMAX) * EX_ROW)
                    for d in range_constexpr(1, WORLD):
                        dr = _rsrc(rot[d] + send_off, NMAX * EX_ROW)
                        buffer_ops.buffer_store(Vec.from_elements([v.bitcast(I), tag, ix, tag], I), dr, lane * 4,
                                                mask=lane < i32_n, cache_modifier=SYS)
                    for d in range_constexpr(1, WORLD):
                        src = (i32_rank + d) & 7
                        word = rot[0] + I64(((par * WORLD + src) * NMAX + rr) * EX_ROW)
                        spin_until(word + I64(4), tag)
                        spin_until(word + I64(12), tag)
                        pv_ = flag_load(word).bitcast(F)
                        pi_ = flag_load(word + I64(8))
                        v, ix = _comb(v, ix, pv_, pi_)
                    buffer_ops.buffer_store(Vec.from_elements([ix, tag], I), ws_r, (RES_OFF // 4) + rr * 4,
                                            mask=lane < i32_n, cache_modifier=SC1)
                    buffer_ops.buffer_store(Vec.from_elements([ix, I(0)], I), outr, (rr * k + s) * 2,
                                            mask=lane < i32_n)
                fx.gpu.barrier()
        if wg == 0:
            buffer_ops.buffer_store(base_tag + k, ctr, 0, mask=tx == 0, cache_modifier=SC1)

    @flyc.jit
    def launch(arg_base: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_anchor: fx.Int64, arg_idx: fx.Int64,
               arg_pos: fx.Int64, arg_temp: fx.Int64, arg_seed: fx.Int64, arg_cache: fx.Int64, arg_out: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_n: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64,
               p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64,
               stream: fx.Stream):
        kernel(arg_base, arg_w1, arg_w2, arg_anchor, arg_idx, arg_pos, arg_temp, arg_seed, arg_cache, arg_out, arg_ws,
               arg_ctr, i32_n, i32_rank, p0, p1, p2, p3, p4, p5, p6, p7).launch(grid=(NWG, 1, 1), block=(NT, 1, 1),
                                                                                stream=stream)

    return launch
