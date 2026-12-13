# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank bf16 all-reduce + Ergo sublayer boundary (shared-expert norm, post norm, gated residual, next input
norm), one workgroup per row.

The exchange is that of ``norm/allreduce_attnres_rmsnorm_h7168_ranks8`` (posted writes into uncached mailboxes, the data
as its own signal, two mailbox sets per phase alternating with a per-row call parity), for one or two inputs per call:
rank ``me`` reduces columns [me * 1024, (me + 1) * 1024) of every input over the eight partials (rank order, fp32, one
bf16 rounding), then every rank runs the boundary on the full row. A mailbox slot holds the slices of both inputs
whatever the call, so calls with and without a shared expert use one layout and the parity argument of the source
holds. Eight compute waves hold two 16 B packs of columns per input per thread; a ninth wave reduces this rank's
slices. The three row norms (shared, branch, residual) are wave sums combined through LDS in wave order.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir.dialects import arith as _arith
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, as_ir_value
from flydsl.expr.typing import Vector as Vec

from .norm_math import (
    H, PRELOAD_HINTS, SYS, WORLD, compiler_barrier, lds_load16, lds_store16, load_ptrs, pk_bf16, rsq, sel, vstore,
    wave_sum_lane63,
)

NC = H // 16  # compute threads: thread t owns the 16 B packs of columns 8t and 8(t + NC) of every input
NW = NC // 64
PACKS = 2
POS = H // 8  # 16 B packs of a row
ROW_B = H * 2
MAX_INPUTS = 2
MAX_ROWS = 1024
# One phase and parity of mailboxes holds [row][source rank][input][slice]: H * 2 * MAX_INPUTS bytes a row whatever
# the rank count.
BUF_BYTES = 4 * MAX_ROWS * ROW_B * MAX_INPUTS
WORLDS = (4, 8)
EMPTY = -1
PROBES = 7  # probe packets per peer slice
NORMS = 3  # shared, branch, residual


def _unpack8(pk):
    """The eight bf16 of a 16 B pack as fp32, in column order."""
    out = []
    for i in range(4):
        dw = fx.Int32(pk[i])
        out += [(dw << 16).bitcast(fx.Float32), (dw & -65536).bitcast(fx.Float32)]
    return out


def _pack8(v):
    return Vec.from_elements([pk_bf16(v[2 * i], v[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)


def _round_bf16(v):
    return _unpack8(_pack8(v))


def _empty(v):
    return (fx.Int32(v[0]) == EMPTY) | (fx.Int32(v[1]) == EMPTY) | (fx.Int32(v[2]) == EMPTY) | (
        fx.Int32(v[3]) == EMPTY)


def _any_empty(big, n):
    """True if any dword of the first ``n`` packets of ``big`` is the empty marker (unsigned max == 0xFFFFFFFF)."""
    m = as_ir_value(fx.Int32(big[0]))
    for k in range(1, 4 * n):
        m = _arith.maxui(m, as_ir_value(fx.Int32(big[k])))
    return fx.Int32(m) == EMPTY


def _sendable(v):
    """The pack with a 0xFFFFFFFF dword changed (such a dword is two bf16 NaNs)."""
    return Vec.from_elements(
        [(fx.Int32(v[i]) == EMPTY).select(fx.Int32(EMPTY - 1), fx.Int32(v[i])) for i in range_constexpr(4)], fx.Int32)


@functools.cache
@launcher
def compile_allreduce_ergo_residual_rmsnorm(shared: bool, world: int = WORLD):
    """``shared``: a second input (the shared expert's partial) is reduced and normalized into the branch.
    ``world``: the rank count (4 or 8)."""
    assert world in WORLDS
    nin = 2 if shared else 1
    name = f"allreduce_ergo_residual_rmsnorm_h8192_ranks{world}" + ("_shared" if shared else "")
    block = NC + 64
    slice_t = POS // world  # packs of one rank's slice
    slice_b = H * 2 // world
    slot_b = MAX_INPUTS * slice_b  # one (row, source) mailbox slot: the slices of both inputs
    own_n = slice_t // 64  # packs of this rank's slice a lane of the exchange wave reduces
    pack_step = NC // slice_t  # slices between a compute thread's two packs

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NORMS * 8, 16]
        own: fx.Array[fx.Int32, nin * slice_t * 4, 16]

    @flyc.kernel(name=name, known_block_size=[block, 1, 1])
    def kernel(
        i32_me: fx.Int32,
        arg_x: fx.Int64,
        arg_s: fx.Int64,
        arg_bufs: fx.Int64,
        arg_cnt: fx.Int64,
        arg_res: fx.Int64,
        arg_rout: fx.Int64,
        arg_pw: fx.Int64,
        arg_bc: fx.Int64,
        arg_rc: fx.Int64,
        arg_nw: fx.Int64,
        arg_ss: fx.Int64,
        arg_next: fx.Int64,
        i32_eps: fx.Int32,
    ):
        tx, row = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        l_part = fx.Int32(fx.ptrtoint(smem.part.ptr))
        l_own = fx.Int32(fx.ptrtoint(smem.own.ptr))
        inv_h = fx.Float32(1.0 / H)
        eps = i32_eps.bitcast(fx.Float32)

        def pack(rsrc, o, mask=None, cm=0):
            return Vec(buffer_ops.buffer_load(rsrc, o, vec_width=4, dtype=fx.Int32, mask=mask, cache_modifier=cm))

        def at(addr, nbytes):
            return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

        bs = load_ptrs(arg_bufs, world)
        cr = at(arg_cnt, MAX_ROWS * 4)
        e = fx.Int32(buffer_ops.buffer_load(cr, row, vec_width=1, dtype=fx.Int32, is_scalar=True))
        par = e & 1
        mine = sel(i32_me, bs)
        rs_mine = at(mine, BUF_BYTES)
        inputs = [arg_x, arg_s][:nin]

        def slot32(phase, src, inp):
            """Byte offset of the (row, src, input) slice in a mailbox set of ``phase`` (0, 1)."""
            return (((phase * 2 + par) * MAX_ROWS + row) * world + src) * slot_b + inp * slice_b

        def mbox_load(off_bytes, ok):
            return pack(rs_mine, off_bytes // 4, ok, SYS)

        def mbox_store(off_bytes, v, ok):
            buffer_ops.buffer_store(v, rs_mine, off_bytes // 4, mask=ok, cache_modifier=SYS)

        empty = Vec.from_elements([fx.Int32(EMPTY)] * 4, fx.Int32)

        def poll_all(addrs, oks, firsts):
            """The mailbox packets at ``addrs`` (those with ``oks``), re-read together until none holds an empty
            dword."""
            n = len(addrs)
            big = Vec.from_elements([fx.Int32(f[k]) for f in firsts for k in range(4)], fx.Int32)
            while _any_empty(big, n):
                compiler_barrier()
                news = [mbox_load(a, ok) for a, ok in zip(addrs, oks)]
                big = Vec.from_elements([fx.Int32(v[k]) for v in news for k in range(4)], fx.Int32)
            return [Vec.from_elements([fx.Int32(big[4 * i + k]) for k in range(4)], fx.Int32) for i in range(n)]

        sl = tx // slice_t  # compute thread: slice of its pack 0 (pack 1 lies in slice sl + pack_step)
        idx = tx - sl * slice_t

        def block_sum(value, slot):
            """Sum over the row of the per-thread ``value``: wave sums in LDS, added in wave order (one barrier)."""
            part = smem.part.ptr
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            s = wave_sum_lane63(value)
            if lane == 63:
                part[slot * 8 + wave] = s
            fx.gpu.barrier()
            a = lds_load16(l_part + slot * 32).bitcast(fx.Float32)
            b = lds_load16(l_part + slot * 32 + 16).bitcast(fx.Float32)
            return ((a[0] + a[1]) + (a[2] + a[3])) + ((b[0] + b[1]) + (b[2] + b[3]))

        def exchange():
            """The ninth wave: phase 1 in, reduce this rank's slices, phase 2 out, own slices into LDS."""
            cl = tx - NC
            fx.rocdl.s_setprio(3)
            own_idx = [cl + 64 * j for j in range(own_n)]
            mine_parts = []
            for i in range_constexpr(nin):
                xrow = at(inputs[i] + fx.Int64(row) * ROW_B, ROW_B)
                mine_parts.append([pack(xrow, (i32_me * slice_t + own_idx[j]) * 4) for j in range_constexpr(own_n)])
            pr_ok = cl < (world - 1) * PROBES
            sp = cl // PROBES
            pr_rank = sp + (sp >= i32_me).select(fx.Int32(1), fx.Int32(0))
            pr_addr = slot32(0, pr_rank, 0) + ((cl - sp * PROBES + 1) * (slice_t // PROBES) - 1) * 16
            probe = mbox_load(pr_addr, pr_ok)
            while pr_ok & _empty(probe):
                compiler_barrier()
                probe = mbox_load(pr_addr, pr_ok)
            for i in range_constexpr(nin):  # one input at a time: the template's register footprint
                flat = [(s, j) for j in range(own_n) for s in range(world)]
                addrs = [slot32(0, s, i) + own_idx[j] * 16 for s, j in flat]
                oks = [i32_me != s for s, j in flat]
                got = poll_all(addrs, oks, [mbox_load(a, ok) for a, ok in zip(addrs, oks)])
                for j in range_constexpr(own_n):
                    srcs = [(i32_me == r_).select(mine_parts[i][j], got[flat.index((r_, j))]) for r_ in range(world)]
                    lo = (srcs[0] << 16).bitcast(fx.Float32)
                    hi = (srcs[0] & -65536).bitcast(fx.Float32)
                    for r_ in range_constexpr(1, world):
                        lo = lo + (srcs[r_] << 16).bitcast(fx.Float32)
                        hi = hi + (srcs[r_] & -65536).bitcast(fx.Float32)
                    red = Vec.from_elements([pk_bf16(lo[k], hi[k]) for k in range_constexpr(4)], fx.Int32)
                    send = _sendable(red)
                    for d in range_constexpr(world):
                        if i32_me != d:
                            vstore(bs[d] + fx.Int64(slot32(1, i32_me, i) + own_idx[j] * 16), send)
                    lds_store16(l_own + (i * slice_t + own_idx[j]) * 16, red)
                for q in range_constexpr(len(flat)):
                    mbox_store(addrs[q], empty, oks[q])
            fx.rocdl.s_waitcnt(lgkmcnt=0)

        def compute():
            """The eight compute waves: send phase 1, receive phase 2, the boundary."""
            off = [(tx + p * NC) * 4 for p in range(PACKS)]  # dword offsets of this thread's 16 B packs
            xp = []
            for i in range_constexpr(nin):
                xrow = at(inputs[i] + fx.Int64(row) * ROW_B, ROW_B)
                xp.append([pack(xrow, off[p]) for p in range_constexpr(PACKS)])
                for p in range_constexpr(PACKS):
                    k = sl + pack_step * p
                    if k != i32_me:
                        vstore(sel(k, bs) + fx.Int64(slot32(0, i32_me, i) + idx * 16), _sendable(xp[i][p]))
            # weights and the residual while the packets travel (fp32: two 16 B loads per pack)
            wr = [at(a, H * 4) for a in (arg_pw, arg_bc, arg_rc, arg_nw)]
            rrow = at(arg_res + fx.Int64(row) * (H * 4), H * 4)

            def f32x8(rsrc, p):
                lo = Vec(buffer_ops.buffer_load(rsrc, off[p] * 2, vec_width=4, dtype=fx.Float32))
                hi = Vec(buffer_ops.buffer_load(rsrc, off[p] * 2 + 4, vec_width=4, dtype=fx.Float32))
                return [fx.Float32(lo[k]) for k in range(4)] + [fx.Float32(hi[k]) for k in range(4)]

            pw, bc, rc, nw = ([f32x8(w, p) for p in range_constexpr(PACKS)] for w in wr)
            resid = [f32x8(rrow, p) for p in range_constexpr(PACKS)]
            if const_expr(shared):
                ssr = at(arg_ss, H * 4)
                sscale = [f32x8(ssr, p) for p in range_constexpr(PACKS)]
            ks = [sl + pack_step * p for p in range(PACKS)]
            recv = []
            for i in range_constexpr(nin):
                addrs = [slot32(1, k, i) + idx * 16 for k in ks]
                oks = [k != i32_me for k in ks]
                got = poll_all(addrs, oks, [mbox_load(addrs[p], oks[p]) for p in range(PACKS)])
                for p in range_constexpr(PACKS):
                    mbox_store(addrs[p], empty, oks[p])
                recv.append(got)
            fx.gpu.barrier()  # the reduced own slices are in LDS
            u = []
            for i in range_constexpr(nin):
                own_d = lds_load16(l_own + (i * slice_t + idx) * 16)
                u.append([_unpack8(Vec.from_elements([(ks[p] == i32_me).select(fx.Int32(own_d[k]),
                                                                               fx.Int32(recv[i][p][k]))
                                                      for k in range_constexpr(4)], fx.Int32))
                          for p in range_constexpr(PACKS)])
            b = u[0]
            if const_expr(shared):
                sq = fx.Float32(0.0)
                for p in range_constexpr(PACKS):
                    for v in u[1][p]:
                        sq = fx.math.fma(v, v, sq)
                r_s = rsq(block_sum(sq, 0) * inv_h + eps)
                nb = []
                for p in range_constexpr(PACKS):
                    sh = _round_bf16([u[1][p][c] * r_s * sscale[p][c] for c in range(8)])
                    nb.append(_round_bf16([b[p][k] + sh[k] for k in range(8)]))
                b = nb
            sq = fx.Float32(0.0)
            for p in range_constexpr(PACKS):
                for v in b[p]:
                    sq = fx.math.fma(v, v, sq)
            r_b = rsq(block_sum(sq, 1) * inv_h + eps)
            res = [[bc[p][k] * (b[p][k] * r_b * pw[p][k]) + rc[p][k] * resid[p][k] for k in range(8)]
                   for p in range_constexpr(PACKS)]
            routr = at(arg_rout + fx.Int64(row) * (H * 4), H * 4)
            sq = fx.Float32(0.0)
            for p in range_constexpr(PACKS):
                buffer_ops.buffer_store(Vec.from_elements(res[p][:4], fx.Float32), routr, off[p] * 2)
                buffer_ops.buffer_store(Vec.from_elements(res[p][4:], fx.Float32), routr, off[p] * 2 + 4)
                for v in res[p]:
                    sq = fx.math.fma(v, v, sq)
            r_r = rsq(block_sum(sq, 2) * inv_h + eps)
            nrow = at(arg_next + fx.Int64(row) * ROW_B, ROW_B)
            for p in range_constexpr(PACKS):
                buffer_ops.buffer_store(_pack8([res[p][k] * r_r * nw[p][k] for k in range(8)]), nrow, off[p])

        if tx >= NC:
            exchange()
            fx.gpu.barrier()  # the compute waves' read of the own slices (and every wave has read counts[row])
            if tx == NC:
                buffer_ops.buffer_store(e + 1, cr, row)
            for _ in range_constexpr(nin + 1):  # their block sums
                fx.gpu.barrier()
        else:
            compute()

    @flyc.jit
    def launch(
        i32_m: fx.Int32, i32_me: fx.Int32, arg_x: fx.Int64, arg_s: fx.Int64, arg_bufs: fx.Int64, arg_cnt: fx.Int64,
        arg_res: fx.Int64, arg_rout: fx.Int64, arg_pw: fx.Int64, arg_bc: fx.Int64, arg_rc: fx.Int64,
        arg_nw: fx.Int64, arg_ss: fx.Int64, arg_next: fx.Int64, i32_eps: fx.Int32, stream: fx.Stream,
    ):
        kernel(i32_me, arg_x, arg_s, arg_bufs, arg_cnt, arg_res, arg_rout, arg_pw, arg_bc, arg_rc, arg_nw, arg_ss,
               arg_next, i32_eps).launch(grid=(fx.Int64(i32_m), 1, 1), block=(block, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
