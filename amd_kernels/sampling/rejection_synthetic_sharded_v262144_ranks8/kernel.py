# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Synthetic rejection sampling over a vocabulary held as 8 shards of 32768 columns, two launches, 8 ranks.

Every rank runs the same two launches on its own shard; only per-request scalars cross the link.
Stats launch: one 256-thread workgroup per (request, 4096-column chunk of the shard). Each redoes the request's
decision (lane j is step j: the Philox draw against the rate, a ballot gives the accepted count ``acc``, identical on
all ranks: it reads only replicated inputs) and, when row ``acc`` takes a residual draw, the chunk's (max, sum exp)
of the target row / T and of the draft row / Td. The chunks of a request run on one XCD (workgroup w on XCD w % 8)
and meet in its L2: the last to take the request's ticket folds them to the shard's two (max, sum) pairs, sends them
to the 7 peers and receives theirs (epoch-tagged 8-byte words into the peer's block, polled in the own block: the
``ll`` hand-off of ``collectives/handshake_ranks8``) and writes the global log-sum-exps of the row. Gumbel launch:
the same workgroups scan their chunk of the resample row (residual or target row plus the murmur3 Gumbel noise, the
plain argmax at temperature 0), the last of a request folds the chunks to the shard's (value, lowest id), trades it
with the peers the same way and every rank writes the request's tokens. Requests without a residual draw skip the
first hand-off (the same on every rank, so the epochs stay aligned).
``compile_fused`` (the served path) runs both phases in one launch: a request's chunk workgroups (co-resident, one
XCD) keep their target and draft columns in registers, the last of phase 1 publishes the global lse words with a
ready word (its epoch, agent scope) and the others poll it before the scan.
Ticket words are atomics (counting only) and are zero again at the end of every launch; each output has one writer.
exp and log are v_exp_f32 / v_log_f32 (last bits differ from Triton's).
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
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .reference import V, VS

F, I, I64 = fx.Float32, fx.Int32, fx.Int64
NT = 256
CH = 4096  # columns of a chunk
NCH = VS // CH  # 8 chunks per shard
NQ = CH // (NT * 8)  # 2 eight-column loads per thread
SMAX = 8  # draft steps
MAX_REQS = 64
SC1 = 0x10  # agent-scope (cross-XCD) stores / loads
INF = float("inf")
NEG_INF_BITS = -8388608
BIG = 1 << 30
LARGE = 0x7FFFFFF0
U_MIN = 4.6566127342e-10

# local workspace (bytes)
P1_OFF = 0  # [MAX_REQS, NCH, 4] fp32 chunk stats
P2_OFF = P1_OFF + MAX_REQS * NCH * 16  # [MAX_REQS, NCH, 2] chunk winners
G_OFF = P2_OFF + MAX_REQS * NCH * 8  # [MAX_REQS, 4] global lse target / draft
TK_OFF = G_OFF + MAX_REQS * 16  # [2, MAX_REQS] tickets, one 128-byte line each
WORKSPACE_BYTES = TK_OFF + 2 * MAX_REQS * 128
# per-rank peer block (bytes): two hand-off regions, each [2 parity, MAX_REQS, 8 sources, W words] x 8 bytes
W1, W2 = 4, 2
R1_OFF = 0
R2_OFF = R1_OFF + 2 * MAX_REQS * WORLD * W1 * 8
BLOCK_BYTES = R2_OFF + 2 * MAX_REQS * WORLD * W2 * 8


def _fbits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


LOG2E = _fbits(0x3FB8AA3B)
LN2 = _fbits(0x3F317218)
_C = [float(struct.unpack("<f", struct.pack("<f", 1.0 / k))[0]) for k in range(1, 9)]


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


def _fmax(a, b):
    return (a > b).select(a, b)


def _exp2(y):
    return F(_rocdl_ops.exp2(T.f32, fx.as_ir_value(y)))


def _exp(d):
    return _exp2(d * F(LOG2E))


def _log(x):
    return fx.math.log2(x, fastmath=fx.FastMathFlags.afn) * F(LN2)


def _log1p_neg(v):
    """vLLM's ``_log1p_neg_stable``: log(1 - v) for v in [0, 1]."""
    p = F(_C[7])
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = fx.math.fma(v, p, F(_C[k - 1]))
    series = (v * F(-1.0)) * p
    one_m = F(1.0) - v
    direct = _log((one_m > F(5.960464477539063e-08)).select(one_m, F(5.960464477539063e-08)))
    return (v < F(0.25)).select(series, direct)


def _noise(h0, col_c1):
    """fp32 Gumbel noise of the vocab id whose product with 0xCC9E2D51 is ``col_c1``."""
    k = _rotl(col_c1, 15) * _i32(0x1B873593)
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


def _umulhi(a, c):
    return (((a.to(I64) & I64(0xFFFFFFFF)) * I64(c)) >> I64(32)).to(I)


def _philox_uniform(k0, k1, c0, c1):
    """Triton's ``tl.rand(seed, pos)`` clamped to its smallest positive value; seed (k0, k1), pos (c0, c1)."""
    c2 = c3 = I(0)
    for _ in range(10):
        a, b = c0, c2
        c0 = _umulhi(b, 0xCD9E8D57) ^ c1 ^ k0
        c2 = _umulhi(a, 0xD2511F53) ^ c3 ^ k1
        c1 = b * _i32(0xCD9E8D57)
        c3 = a * _i32(0xD2511F53)
        k0 = k0 + _i32(0x9E3779B9)
        k1 = k1 + _i32(0xBB67AE85)
    x = (c0 < 0).select(c0 * -1 - 1, c0)
    u = x.to(F) * F(U_MIN)
    return (u > F(U_MIN)).select(u, F(U_MIN))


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
    """The maximum, lowest id first."""
    keep = (v1 > v2) | ((v1 == v2) & (i1 < i2))
    return keep.select(v1, v2), keep.select(i1, i2)


def _merge(a, b):
    """(max, sum exp(x - max)) of two partials."""
    m = _fmax(a[0], b[0])
    sa = (a[0] > F(-INF)).select(a[1] * _exp(a[0] - m), F(0.0))
    sb = (b[0] > F(-INF)).select(b[1] * _exp(b[0] - m), F(0.0))
    return m, sa + sb


def _unpack(w, k):
    return ((w << 16) if k == 0 else (w & -65536)).bitcast(F)


def _readlane(v, k):
    if v.dtype == F:
        return I(_rocdl_ops.readlane(T.i32, fx.as_ir_value(v.bitcast(I)), fx.as_ir_value(k))).bitcast(F)
    return I(_rocdl_ops.readlane(T.i32, fx.as_ir_value(v), fx.as_ir_value(k)))


def _uni(v):
    return I(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(v)))


def _atomic(ptr_i64, op, value):
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), ptr_i64)
    return I(_llvm.AtomicRMWOp(op, ptr.llvm_ptr, I(value).ir_value(), _llvm.AtomicOrdering.monotonic,
                               syncscope="agent", alignment=4).result)


def _rsrc(addr, nbytes=LARGE):
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


class _Req:
    """The request of a workgroup and its replicated decision (every workgroup and rank computes the same)."""

    def __init__(self, wg, i32_reqs, lane, args):
        (arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates) = args
        r = (wg // (8 * NCH)) * 8 + wg % 8
        self.ch = (wg // 8) % NCH
        self.live = r < i32_reqs
        self.req = self.live.select(r, I(0))
        cur = _rsrc(arg_cu)
        base = _uni(I(buffer_ops.buffer_load(cur, self.req, vec_width=1, dtype=I)))
        n = _uni(I(buffer_ops.buffer_load(cur, self.req + 1, vec_width=1, dtype=I))) - base
        self.base, self.n = base, n
        slot = _uni(I(buffer_ops.buffer_load(_rsrc(arg_idx), self.req, vec_width=1, dtype=I)))
        self.slot = slot
        self.temp = _uni(I(buffer_ops.buffer_load(_rsrc(arg_temp), slot, vec_width=1, dtype=I))).bitcast(F)
        self.dtemp = _uni(I(buffer_ops.buffer_load(_rsrc(arg_dtemp), slot, vec_width=1, dtype=I))).bitcast(F)
        sd = Vec(buffer_ops.buffer_load(_rsrc(arg_seed), slot * 2, vec_width=2, dtype=I))
        self.seed_lo, self.seed_hi = _uni(I(sd[0])), _uni(I(sd[1]))
        step = (lane < SMAX).select(lane, I(SMAX - 1))
        is_step = lane < n - 1
        row = base + (is_step.select(step, I(0)))
        dsr, psr = _rsrc(arg_ds), _rsrc(arg_pos)
        tk = Vec(buffer_ops.buffer_load(dsr, (row + 1) * 2, vec_width=2, dtype=I))
        pv = Vec(buffer_ops.buffer_load(psr, row * 2, vec_width=2, dtype=I))
        rate = I(buffer_ops.buffer_load(_rsrc(arg_rates), step, vec_width=1, dtype=I)).bitcast(F)
        u = _philox_uniform(self.seed_lo, self.seed_hi, I(pv[0]), I(pv[1]))
        accept = is_step & (I(tk[1]) >= 0) & (u < rate)
        bal = I64(fx.rocdl.ballot(T.i64, accept))
        run = I(1)
        acc = I(0)
        for k in range_constexpr(SMAX):
            run = run & ((bal >> I64(k)) & I64(1)).to(I)
            acc = acc + run
        self.acc = acc
        self.tok = I(tk[0])
        self.greedy = self.temp == F(0.0)
        self.bonus = acc == n - 1
        tok_a = _readlane(I(tk[1]), acc)  # high word of the draft token of step acc: < 0 for a placeholder
        self.residual = ~self.greedy & ~self.bonus & (tok_a >= 0)
        self.row = base + acc  # the resample row
        self.ds_row = dsr
        self.arg_pos = arg_pos


def _ll_exchange(words, rot, rank, region, w, req, e, lane):
    """Send ``words`` (scalars) to the 7 peers and return theirs: ``out[d][k]`` is word k of rank (rank + d) % 8
    (d = 1..7), as scalars. Wave-level; every rank calls it for the same (region, req) in the same order."""
    par = e & 1
    rowsz = w * 8
    send_off = I64(region) + I64(((par * MAX_REQS + req) * WORLD + rank) * rowsz)
    payload = words[w - 1]
    for k in range_constexpr(w - 2, -1, -1):
        payload = (lane == k).select(words[k], payload)
    for d in range_constexpr(1, WORLD):
        dr = _rsrc(rot[d] + send_off, rowsz)
        buffer_ops.buffer_store(Vec.from_elements([payload, e], I), dr, lane * 2, mask=lane < w, cache_modifier=SYS)
    recv_base = rot[0] + I64(region) + I64((par * MAX_REQS + req) * WORLD * rowsz) + I64((lane % w) * 8)
    out = []
    for d in range_constexpr(1, WORLD):
        word = recv_base + I64(((rank + d) & 7) * rowsz)
        spin_until(word + I64(4), e)
        v = flag_load(word)
        out.append([_readlane(v, I(k)) for k in range_constexpr(w)])
    return out


def _common_args():
    return ("arg_logits", "arg_draft", "arg_ds", "arg_pos", "arg_cu", "arg_idx", "arg_temp", "arg_dtemp", "arg_seed",
            "arg_rates", "arg_ws", "arg_ctr")


@launcher
def compile_stats(draft_full: bool):
    """Launch 1: chunk stats of the resample row, the shard fold and the first hand-off (global lse)."""
    DV = V if draft_full else VS

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, 20]

    @flyc.kernel(name="rejection_synthetic_sharded_stats_v262144_ranks8" + ("_dfull" if draft_full else "_dshard"),
                 known_block_size=[NT, 1, 1])
    def kernel(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_reqs: fx.Int32, i32_nspec: fx.Int32, i32_rank: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64):
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = _uni(tx // 64)
        rot = [p0, p1, p2, p3, p4, p5, p6, p7]
        q = _Req(wg, i32_reqs, lane, (arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates))
        wsr = _rsrc(arg_ws, WORKSPACE_BYTES)
        work = q.live & q.residual
        tm, ts, dm, dsum = F(-INF), F(0.0), F(-INF), F(0.0)
        if work:
            temp_eff = q.temp
            rt = F(1.0) / temp_eff
            rtd = F(1.0) / q.dtemp
            xr = _rsrc(arg_logits + I64(q.row) * (VS * 2), VS * 2)
            dcol = (i32_rank * VS) if const_expr(draft_full) else I(0)
            dr = _rsrc(arg_draft + (I64(q.slot) * i32_nspec + I64(q.acc)) * (DV * 2) + I64(dcol) * 2, VS * 2)
            xs, ds = [], []
            for qq in range_constexpr(NQ):
                col = q.ch * CH + qq * (NT * 8) + tx * 8
                xw = Vec(buffer_ops.buffer_load(xr, col // 2, vec_width=4, dtype=I))
                dw = Vec(buffer_ops.buffer_load(dr, col // 2, vec_width=4, dtype=I))
                for k in range_constexpr(8):
                    xs.append(_unpack(I(xw[k // 2]), k % 2) * rt)
                    ds.append(_unpack(I(dw[k // 2]), k % 2) * rtd)

            def ms(vals):
                m = vals[0]
                for e_ in vals[1:]:
                    m = _fmax(m, e_)
                ml = (m > F(-INF)).select(m, F(0.0)) * F(LOG2E)
                s = F(0.0)
                for e_ in vals:
                    s = s + _exp2(fx.math.fma(e_, F(LOG2E), ml * F(-1.0)))
                return m, s

            t_ = ms(xs)
            d_ = ms(ds)
            for m_ in (1, 2, 4, 8, 16, 32):
                t_ = _merge(t_, (_xor_lane_any(t_[0], m_, lane), _xor_lane_any(t_[1], m_, lane)))
                d_ = _merge(d_, (_xor_lane_any(d_[0], m_, lane), _xor_lane_any(d_[1], m_, lane)))
            smem.red.ptr[wave] = t_[0].bitcast(I)
            smem.red.ptr[4 + wave] = t_[1].bitcast(I)
            smem.red.ptr[8 + wave] = d_[0].bitcast(I)
            smem.red.ptr[12 + wave] = d_[1].bitcast(I)
            fx.gpu.barrier()
            t_ = (I(smem.red.ptr[0]).bitcast(F), I(smem.red.ptr[4]).bitcast(F))
            d_ = (I(smem.red.ptr[8]).bitcast(F), I(smem.red.ptr[12]).bitcast(F))
            for w_ in range_constexpr(1, 4):
                t_ = _merge(t_, (I(smem.red.ptr[w_]).bitcast(F), I(smem.red.ptr[4 + w_]).bitcast(F)))
                d_ = _merge(d_, (I(smem.red.ptr[8 + w_]).bitcast(F), I(smem.red.ptr[12 + w_]).bitcast(F)))
            buffer_ops.buffer_store(
                Vec.from_elements([t_[0].bitcast(I), t_[1].bitcast(I), d_[0].bitcast(I), d_[1].bitcast(I)], I),
                wsr, (P1_OFF // 4) + (q.req * NCH + q.ch) * 4, mask=tx == 0)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            cnt_addr = arg_ws + I64(TK_OFF) + I64(q.req) * 128
            if tx == 0:
                smem.red.ptr[16] = _atomic(cnt_addr, _llvm.AtomicBinOp.add, 1)
            fx.gpu.barrier()
            if (I(smem.red.ptr[16]) == NCH - 1) & (wave == 0):
                pb = lane < NCH
                pw = Vec(buffer_ops.buffer_load(wsr, (P1_OFF // 4) + (q.req * NCH + lane % NCH) * 4, vec_width=4,
                                                dtype=I))
                t_ = (pb.select(I(pw[0]), I(NEG_INF_BITS)).bitcast(F), pb.select(I(pw[1]), I(0)).bitcast(F))
                d_ = (pb.select(I(pw[2]), I(NEG_INF_BITS)).bitcast(F), pb.select(I(pw[3]), I(0)).bitcast(F))
                for m_ in (1, 2, 4):
                    t_ = _merge(t_, (_xor_lane_any(t_[0], m_, lane), _xor_lane_any(t_[1], m_, lane)))
                    d_ = _merge(d_, (_xor_lane_any(d_[0], m_, lane), _xor_lane_any(d_[1], m_, lane)))
                words = [_readlane(t_[0], I(0)).bitcast(I), _readlane(t_[1], I(0)).bitcast(I),
                         _readlane(d_[0], I(0)).bitcast(I), _readlane(d_[1], I(0)).bitcast(I)]
                ctr = _rsrc(arg_ctr, 4 * 2 * MAX_REQS)
                e = _uni(I(buffer_ops.buffer_load(ctr, q.req, vec_width=1, dtype=I))) + 1
                peers = _ll_exchange(words, rot, i32_rank, R1_OFF, W1, q.req, e, lane)
                gt = (words[0].bitcast(F), words[1].bitcast(F))
                gd = (words[2].bitcast(F), words[3].bitcast(F))
                for pw_ in peers:
                    gt = _merge(gt, (pw_[0].bitcast(F), pw_[1].bitcast(F)))
                    gd = _merge(gd, (pw_[2].bitcast(F), pw_[3].bitcast(F)))
                lse_t = gt[0] + _log(gt[1])
                lse_d = gd[0] + _log(gd[1])
                buffer_ops.buffer_store(Vec.from_elements([lse_t.bitcast(I), lse_d.bitcast(I)], I), wsr,
                                        (G_OFF // 4) + q.req * 4, mask=lane == 0)
                buffer_ops.buffer_store(e, ctr, q.req, mask=lane == 0)
                _atomic(cnt_addr, _llvm.AtomicBinOp.xchg, 0)

    @flyc.jit
    def launch(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, i32_reqs: fx.Int32, i32_nspec: fx.Int32, i32_rank: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, i32_grid: fx.Int32, stream: fx.Stream):
        kernel(arg_logits, arg_draft, arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates,
               arg_ws, arg_ctr, i32_reqs, i32_nspec, i32_rank, p0, p1, p2, p3, p4, p5, p6, p7).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch


@launcher
def compile_gumbel(draft_full: bool):
    """Launch 2: the chunk scan of the resample row, the shard fold, the second hand-off and the tokens."""
    DV = V if draft_full else VS

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, 12]

    @flyc.kernel(name="rejection_synthetic_sharded_gumbel_v262144_ranks8" + ("_dfull" if draft_full else "_dshard"),
                 known_block_size=[NT, 1, 1])
    def kernel(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, arg_out: fx.Int64, arg_ns: fx.Int64, i32_reqs: fx.Int32,
               i32_nspec: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64):
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = _uni(tx // 64)
        rot = [p0, p1, p2, p3, p4, p5, p6, p7]
        q = _Req(wg, i32_reqs, lane, (arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates))
        wsr = _rsrc(arg_ws, WORKSPACE_BYTES)
        g = Vec(buffer_ops.buffer_load(wsr, (G_OFF // 4) + q.req * 4, vec_width=2, dtype=I))
        lse_t, lse_d = _uni(I(g[0])).bitcast(F), _uni(I(g[1])).bitcast(F)
        pa = Vec(buffer_ops.buffer_load(_rsrc(q.arg_pos), q.row * 2, vec_width=2, dtype=I))
        pos_lo = _uni(I(pa[0]))
        h0 = _mix(_mix(_mix(I(0), q.seed_lo), q.seed_hi), pos_lo)
        temp_eff = q.greedy.select(F(1.0), q.temp)
        rt = F(1.0) / temp_eff
        rtd = F(1.0) / q.residual.select(q.dtemp, F(1.0))
        nlse_t = lse_t * F(-1.0)
        nlse_d = lse_d * F(-1.0)
        xr = _rsrc(arg_logits + I64(q.row) * (VS * 2), VS * 2)
        dcol = (i32_rank * VS) if const_expr(draft_full) else I(0)
        dstep = q.bonus.select(I(0), q.acc)
        dr = _rsrc(arg_draft + (I64(q.slot) * i32_nspec + I64(dstep)) * (DV * 2) + I64(dcol) * 2, VS * 2)
        gcol0 = i32_rank * VS
        bv, bi = F(-INF), I(BIG)
        for qq in range_constexpr(NQ):
            col = q.ch * CH + qq * (NT * 8) + tx * 8
            xw = Vec(buffer_ops.buffer_load(xr, col // 2, vec_width=4, dtype=I))
            dw = Vec(buffer_ops.buffer_load(dr, col // 2, vec_width=4, dtype=I, mask=q.residual))
            for k in range_constexpr(8):
                xk = _unpack(I(xw[k // 2]), k % 2)
                tlp = fx.math.fma(xk, rt, nlse_t)
                dlp = fx.math.fma(_unpack(I(dw[k // 2]), k % 2), rtd, nlse_d)
                ratio = _exp(dlp - tlp)
                res = (ratio < F(1.0)).select(tlp + _log1p_neg(ratio), F(-INF))
                base = q.residual.select(res, xk * rt)
                gc = gcol0 + col + k
                noise = _noise(h0, gc * _i32(0xCC9E2D51))
                val = q.greedy.select(base, base + noise)
                better = val > bv
                bv = better.select(val, bv)
                bi = better.select(gc, bi)
        for m in (1, 2, 4, 8, 16, 32):
            bv, bi = _comb(bv, bi, _xor_lane_any(bv, m, lane), _xor_lane(bi, m, lane))
        smem.red.ptr[wave] = bv.bitcast(I)
        smem.red.ptr[4 + wave] = bi
        fx.gpu.barrier()
        bv = I(smem.red.ptr[0]).bitcast(F)
        bi = I(smem.red.ptr[4])
        for w_ in range_constexpr(1, 4):
            bv, bi = _comb(bv, bi, I(smem.red.ptr[w_]).bitcast(F), I(smem.red.ptr[4 + w_]))
        buffer_ops.buffer_store(Vec.from_elements([bv.bitcast(I), bi], I), wsr,
                                (P2_OFF // 4) + (q.req * NCH + q.ch) * 2, mask=(tx == 0) & q.live)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        cnt_addr = arg_ws + I64(TK_OFF + MAX_REQS * 128) + I64(q.req) * 128
        if tx == 0:
            smem.red.ptr[8] = I(-1)
        if (tx == 0) & q.live:
            smem.red.ptr[8] = _atomic(cnt_addr, _llvm.AtomicBinOp.add, 1)
        fx.gpu.barrier()
        if (I(smem.red.ptr[8]) == NCH - 1) & (wave == 0) & q.live:
            pb = lane < NCH
            pw = Vec(buffer_ops.buffer_load(wsr, (P2_OFF // 4) + (q.req * NCH + lane % NCH) * 2, vec_width=2,
                                            dtype=I))
            fv = pb.select(I(pw[0]), I(NEG_INF_BITS)).bitcast(F)
            fi = pb.select(I(pw[1]), I(BIG))
            for m in (1, 2, 4):
                fv, fi = _comb(fv, fi, _xor_lane_any(fv, m, lane), _xor_lane(fi, m, lane))
            words = [_readlane(fv, I(0)).bitcast(I), _readlane(fi, I(0))]
            ctr = _rsrc(arg_ctr, 4 * 2 * MAX_REQS)
            e = _uni(I(buffer_ops.buffer_load(ctr, MAX_REQS + q.req, vec_width=1, dtype=I))) + 1
            peers = _ll_exchange(words, rot, i32_rank, R2_OFF, W2, q.req, e, lane)
            gv, gi = words[0].bitcast(F), words[1]
            for pw_ in peers:
                gv, gi = _comb(gv, gi, pw_[0].bitcast(F), pw_[1])
            token = (gi >= V).select(I(0), gi)
            acc = q.acc
            tokv = Vec(buffer_ops.buffer_load(q.ds_row, (q.base + lane + 1) * 2, vec_width=2, dtype=I,
                                              mask=lane < acc))
            lo = (lane < acc).select(I(tokv[0]), (lane == acc).select(token, I(-1)))
            outr = _rsrc(arg_out)
            buffer_ops.buffer_store(Vec.from_elements([lo, (lo < 0).select(I(-1), I(0))], I), outr,
                                    (q.req * (i32_nspec + 1) + lane) * 2, mask=lane < i32_nspec + 1)
            buffer_ops.buffer_store(acc + 1, _rsrc(arg_ns), q.req, mask=lane == 0)
            buffer_ops.buffer_store(e, ctr, MAX_REQS + q.req, mask=lane == 0)
            _atomic(cnt_addr, _llvm.AtomicBinOp.xchg, 0)

    @flyc.jit
    def launch(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, arg_out: fx.Int64, arg_ns: fx.Int64, i32_reqs: fx.Int32,
               i32_nspec: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64, i32_grid: fx.Int32, stream: fx.Stream):
        kernel(arg_logits, arg_draft, arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates,
               arg_ws, arg_ctr, arg_out, arg_ns, i32_reqs, i32_nspec, i32_rank, p0, p1, p2, p3, p4, p5, p6, p7).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch


F_OFF = WORKSPACE_BYTES  # [MAX_REQS] 128-byte lines: the request's global lse is ready (epoch word)
FUSED_WORKSPACE_BYTES = F_OFF + MAX_REQS * 128


@launcher
def compile_fused(draft_full: bool):
    """Both phases in one launch: the chunk workgroups of a request (co-resident, on one XCD) keep their target and
    draft columns in registers, the last of phase 1 publishes the global lse words and a ready word (the epoch), the
    others wait on it and scan the same registers."""
    DV = V if draft_full else VS

    @fx.struct
    class Shared:
        red: fx.Array[fx.Int32, 20]

    @flyc.kernel(name="rejection_synthetic_sharded_fused_v262144_ranks8" + ("_dfull" if draft_full else "_dshard"),
                 known_block_size=[NT, 1, 1])
    def kernel(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, arg_out: fx.Int64, arg_ns: fx.Int64, i32_reqs: fx.Int32,
               i32_nspec: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64):
        tx = fx.thread_idx.x
        wg = fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = _uni(tx // 64)
        rot = [p0, p1, p2, p3, p4, p5, p6, p7]
        q = _Req(wg, i32_reqs, lane, (arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates))
        wsr = _rsrc(arg_ws, FUSED_WORKSPACE_BYTES)
        ctr = _rsrc(arg_ctr, 4 * 2 * MAX_REQS)
        e1 = _uni(I(buffer_ops.buffer_load(ctr, q.req, vec_width=1, dtype=I, cache_modifier=SC1))) + 1
        pa = Vec(buffer_ops.buffer_load(_rsrc(q.arg_pos), q.row * 2, vec_width=2, dtype=I))
        pos_lo = _uni(I(pa[0]))
        temp_eff = q.greedy.select(F(1.0), q.temp)
        rt = F(1.0) / temp_eff
        rtd = F(1.0) / q.residual.select(q.dtemp, F(1.0))
        xr = _rsrc(arg_logits + I64(q.row) * (VS * 2), VS * 2)
        dcol = (i32_rank * VS) if const_expr(draft_full) else I(0)
        dstep = q.bonus.select(I(0), q.acc)
        dr = _rsrc(arg_draft + (I64(q.slot) * i32_nspec + I64(dstep)) * (DV * 2) + I64(dcol) * 2, VS * 2)
        xs, ds = [], []
        for qq in range_constexpr(NQ):
            col = q.ch * CH + qq * (NT * 8) + tx * 8
            xw = Vec(buffer_ops.buffer_load(xr, col // 2, vec_width=4, dtype=I))
            dw = Vec(buffer_ops.buffer_load(dr, col // 2, vec_width=4, dtype=I, mask=q.residual))
            for k in range_constexpr(8):
                xs.append(_unpack(I(xw[k // 2]), k % 2))
                ds.append(_unpack(I(dw[k // 2]), k % 2))
        lse_t, lse_d = F(0.0), F(0.0)
        cnt_addr = arg_ws + I64(TK_OFF) + I64(q.req) * 128
        if q.live & q.residual:
            def ms(vals, sc):
                m = vals[0] * sc
                for e_ in vals[1:]:
                    m = _fmax(m, e_ * sc)
                ml = (m > F(-INF)).select(m, F(0.0)) * F(LOG2E)
                s = F(0.0)
                c = sc * F(LOG2E)
                for e_ in vals:
                    s = s + _exp2(fx.math.fma(e_, c, ml * F(-1.0)))
                return m, s

            t_ = ms(xs, rt)
            d_ = ms(ds, rtd)
            for m_ in (1, 2, 4, 8, 16, 32):
                t_ = _merge(t_, (_xor_lane_any(t_[0], m_, lane), _xor_lane_any(t_[1], m_, lane)))
                d_ = _merge(d_, (_xor_lane_any(d_[0], m_, lane), _xor_lane_any(d_[1], m_, lane)))
            smem.red.ptr[wave] = t_[0].bitcast(I)
            smem.red.ptr[4 + wave] = t_[1].bitcast(I)
            smem.red.ptr[8 + wave] = d_[0].bitcast(I)
            smem.red.ptr[12 + wave] = d_[1].bitcast(I)
            fx.gpu.barrier()
            t_ = (I(smem.red.ptr[0]).bitcast(F), I(smem.red.ptr[4]).bitcast(F))
            d_ = (I(smem.red.ptr[8]).bitcast(F), I(smem.red.ptr[12]).bitcast(F))
            for w_ in range_constexpr(1, 4):
                t_ = _merge(t_, (I(smem.red.ptr[w_]).bitcast(F), I(smem.red.ptr[4 + w_]).bitcast(F)))
                d_ = _merge(d_, (I(smem.red.ptr[8 + w_]).bitcast(F), I(smem.red.ptr[12 + w_]).bitcast(F)))
            buffer_ops.buffer_store(
                Vec.from_elements([t_[0].bitcast(I), t_[1].bitcast(I), d_[0].bitcast(I), d_[1].bitcast(I)], I),
                wsr, (P1_OFF // 4) + (q.req * NCH + q.ch) * 4, mask=tx == 0, cache_modifier=SC1)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                smem.red.ptr[16] = _atomic(cnt_addr, _llvm.AtomicBinOp.add, 1)
            fx.gpu.barrier()
            if (I(smem.red.ptr[16]) == NCH - 1) & (wave == 0):
                pb = lane < NCH
                pw = Vec(buffer_ops.buffer_load(wsr, (P1_OFF // 4) + (q.req * NCH + lane % NCH) * 4, vec_width=4,
                                                dtype=I, cache_modifier=SC1))
                t_ = (pb.select(I(pw[0]), I(NEG_INF_BITS)).bitcast(F), pb.select(I(pw[1]), I(0)).bitcast(F))
                d_ = (pb.select(I(pw[2]), I(NEG_INF_BITS)).bitcast(F), pb.select(I(pw[3]), I(0)).bitcast(F))
                for m_ in (1, 2, 4):
                    t_ = _merge(t_, (_xor_lane_any(t_[0], m_, lane), _xor_lane_any(t_[1], m_, lane)))
                    d_ = _merge(d_, (_xor_lane_any(d_[0], m_, lane), _xor_lane_any(d_[1], m_, lane)))
                words = [_readlane(t_[0], I(0)).bitcast(I), _readlane(t_[1], I(0)).bitcast(I),
                         _readlane(d_[0], I(0)).bitcast(I), _readlane(d_[1], I(0)).bitcast(I)]
                peers = _ll_exchange(words, rot, i32_rank, R1_OFF, W1, q.req, e1, lane)
                gt = (words[0].bitcast(F), words[1].bitcast(F))
                gd = (words[2].bitcast(F), words[3].bitcast(F))
                for pw_ in peers:
                    gt = _merge(gt, (pw_[0].bitcast(F), pw_[1].bitcast(F)))
                    gd = _merge(gd, (pw_[2].bitcast(F), pw_[3].bitcast(F)))
                lg_t = gt[0] + _log(gt[1])
                lg_d = gd[0] + _log(gd[1])
                buffer_ops.buffer_store(Vec.from_elements([lg_t.bitcast(I), lg_d.bitcast(I), e1, I(0)], I), wsr,
                                        (F_OFF // 4) + q.req * 32, mask=lane == 0, cache_modifier=SC1)
                buffer_ops.buffer_store(e1, ctr, q.req, mask=lane == 0, cache_modifier=SC1)
                _atomic(cnt_addr, _llvm.AtomicBinOp.xchg, 0)
            # every chunk workgroup of the request waits for the published lse (the last one finds it at once)
            gw = Vec(buffer_ops.buffer_load(wsr, (F_OFF // 4) + q.req * 32, vec_width=4, dtype=I, cache_modifier=SC1))
            gtag = _uni(I(gw[2]))
            while gtag != e1:
                _llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)
                gw = Vec(buffer_ops.buffer_load(wsr, (F_OFF // 4) + q.req * 32, vec_width=4, dtype=I,
                                                cache_modifier=SC1))
                gtag = _uni(I(gw[2]))
            lse_t = _uni(I(gw[0])).bitcast(F)
            lse_d = _uni(I(gw[1])).bitcast(F)
        h0 = _mix(_mix(_mix(I(0), q.seed_lo), q.seed_hi), pos_lo)
        nlse_t = lse_t * F(-1.0)
        nlse_d = lse_d * F(-1.0)
        gcol0 = i32_rank * VS
        bv, bi = F(-INF), I(BIG)
        for qq in range_constexpr(NQ):
            col = q.ch * CH + qq * (NT * 8) + tx * 8
            for k in range_constexpr(8):
                xk = xs[qq * 8 + k]
                tlp = fx.math.fma(xk, rt, nlse_t)
                dlp = fx.math.fma(ds[qq * 8 + k], rtd, nlse_d)
                ratio = _exp(dlp - tlp)
                res = (ratio < F(1.0)).select(tlp + _log1p_neg(ratio), F(-INF))
                base = q.residual.select(res, xk * rt)
                gc = gcol0 + col + k
                noise = _noise(h0, gc * _i32(0xCC9E2D51))
                val = q.greedy.select(base, base + noise)
                better = val > bv
                bv = better.select(val, bv)
                bi = better.select(gc, bi)
        for m in (1, 2, 4, 8, 16, 32):
            bv, bi = _comb(bv, bi, _xor_lane_any(bv, m, lane), _xor_lane(bi, m, lane))
        fx.gpu.barrier()
        smem.red.ptr[wave] = bv.bitcast(I)
        smem.red.ptr[4 + wave] = bi
        fx.gpu.barrier()
        bv = I(smem.red.ptr[0]).bitcast(F)
        bi = I(smem.red.ptr[4])
        for w_ in range_constexpr(1, 4):
            bv, bi = _comb(bv, bi, I(smem.red.ptr[w_]).bitcast(F), I(smem.red.ptr[4 + w_]))
        buffer_ops.buffer_store(Vec.from_elements([bv.bitcast(I), bi], I), wsr,
                                (P2_OFF // 4) + (q.req * NCH + q.ch) * 2, mask=(tx == 0) & q.live,
                                cache_modifier=SC1)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        cnt2 = arg_ws + I64(TK_OFF + MAX_REQS * 128) + I64(q.req) * 128
        if tx == 0:
            smem.red.ptr[8] = I(-1)
        if (tx == 0) & q.live:
            smem.red.ptr[8] = _atomic(cnt2, _llvm.AtomicBinOp.add, 1)
        fx.gpu.barrier()
        if (I(smem.red.ptr[8]) == NCH - 1) & (wave == 0) & q.live:
            pb = lane < NCH
            pw = Vec(buffer_ops.buffer_load(wsr, (P2_OFF // 4) + (q.req * NCH + lane % NCH) * 2, vec_width=2,
                                            dtype=I, cache_modifier=SC1))
            fv = pb.select(I(pw[0]), I(NEG_INF_BITS)).bitcast(F)
            fi = pb.select(I(pw[1]), I(BIG))
            for m in (1, 2, 4):
                fv, fi = _comb(fv, fi, _xor_lane_any(fv, m, lane), _xor_lane(fi, m, lane))
            words = [_readlane(fv, I(0)).bitcast(I), _readlane(fi, I(0))]
            e = _uni(I(buffer_ops.buffer_load(ctr, MAX_REQS + q.req, vec_width=1, dtype=I))) + 1
            peers = _ll_exchange(words, rot, i32_rank, R2_OFF, W2, q.req, e, lane)
            gv, gi = words[0].bitcast(F), words[1]
            for pw_ in peers:
                gv, gi = _comb(gv, gi, pw_[0].bitcast(F), pw_[1])
            token = (gi >= V).select(I(0), gi)
            acc = q.acc
            tokv = Vec(buffer_ops.buffer_load(q.ds_row, (q.base + lane + 1) * 2, vec_width=2, dtype=I,
                                              mask=lane < acc))
            lo = (lane < acc).select(I(tokv[0]), (lane == acc).select(token, I(-1)))
            outr = _rsrc(arg_out)
            buffer_ops.buffer_store(Vec.from_elements([lo, (lo < 0).select(I(-1), I(0))], I), outr,
                                    (q.req * (i32_nspec + 1) + lane) * 2, mask=lane < i32_nspec + 1)
            buffer_ops.buffer_store(acc + 1, _rsrc(arg_ns), q.req, mask=lane == 0)
            buffer_ops.buffer_store(e, ctr, MAX_REQS + q.req, mask=lane == 0)
            _atomic(cnt2, _llvm.AtomicBinOp.xchg, 0)

    @flyc.jit
    def launch(arg_logits: fx.Int64, arg_draft: fx.Int64, arg_ds: fx.Int64, arg_pos: fx.Int64, arg_cu: fx.Int64,
               arg_idx: fx.Int64, arg_temp: fx.Int64, arg_dtemp: fx.Int64, arg_seed: fx.Int64, arg_rates: fx.Int64,
               arg_ws: fx.Int64, arg_ctr: fx.Int64, arg_out: fx.Int64, arg_ns: fx.Int64, i32_reqs: fx.Int32,
               i32_nspec: fx.Int32, i32_rank: fx.Int32, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64,
               p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64, i32_grid: fx.Int32, stream: fx.Stream):
        kernel(arg_logits, arg_draft, arg_ds, arg_pos, arg_cu, arg_idx, arg_temp, arg_dtemp, arg_seed, arg_rates,
               arg_ws, arg_ctr, arg_out, arg_ns, i32_reqs, i32_nspec, i32_rank, p0, p1, p2, p3, p4, p5, p6, p7).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch
