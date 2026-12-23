# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Four- or eight-rank bf16 all-reduce + Ergo sublayer boundary (shared-expert norm, post norm, gated residual, next
input norm) for any row count: a grid of at most ``MAX_SLOTS`` workgroups, workgroup ``g`` takes rows ``g, g + G, ...``.

The exchange is that of ``norm/allreduce_attnres_rmsnorm_h7168_ranks8`` (posted writes into uncached mailboxes, the data
as its own signal, two mailbox sets per phase alternating with a parity), keyed by workgroup instead of row: each row a
workgroup takes is one use of its mailbox slot and the parity is that of the slot's use count (a counter word per
workgroup, read at entry and written at exit), so all ranks use slot ``g`` for the same rows in the same order. Rank
``me`` reduces columns [me * H / world, (me + 1) * H / world) of every input over the partials (rank order, fp32, one
bf16 rounding); every rank then runs the boundary on the full row. A mailbox slot holds the slices of both inputs
whatever the call, so the variants share one layout.

Reuse of a mailbox set: a rank sends phase 1 of a slot's row k + 1 once it holds every phase-2 packet of row k - 1 (the
same parity set), so phase 1 of the next row travels while this row completes. A reader writes the empty marker back
after reading and waits for those stores to be acknowledged (``s_waitcnt vmcnt(0)``) before the step that lets a peer
refill the packet (its phase-2 sends; the next row's phase 1): a reset still in flight could otherwise land on the
peer's next packet and the poll would never end.

Each of the 512 threads owns two 16 B packs of columns (``tx`` and ``tx + 512``). One reducer thread per (input, pack)
of the own slice polls its world - 1 packets; the reduced packs go through LDS and every thread sends a share of them.

``combined`` (two inputs): the reducers of the shared slice send its squared sum (one packet per peer, its own
mailbox region), every rank adds the world partial sums in rank order, and the owner sends the finished branch slice
``bf16(branch + bf16(shared * rsqrt(mean(shared^2) + eps) * shared_scale))`` instead of both reduced slices: one more
hop, a third fewer bytes. Without it both reduced slices travel and every rank normalizes the shared row itself.

``pushed`` (``combined``, 8 ranks): every rank's ``push_down.py`` launch has put its shared partials into phase 1's
packets of input 1, its own slice included, so this launch sends the branch partials only. A push fills the packets of
all rows at once, so a slot may hold one row per parity: at most two rows a workgroup (``grid_for``). The slots'
parity is still that of ``counts``, which only this launch advances: no other call on the communicator may come between
a push and its boundary. A push overwrites nothing, at either parity and however far a peer lags: it starts after its
rank's previous call has ended, that call needed the last phase-2 packets of every peer, and a peer sends those only
after its resets of the phase-1 packets were acknowledged.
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

NT = 512
NWAVES = NT // 64
PACKS = 2
POS = H // 8  # 16 B packs of a row
ROW_B = H * 2
MAX_INPUTS = 2
MAX_SLOTS = 256
# [phase][parity][slot][source rank][input][slice]: H * 2 * MAX_INPUTS bytes a slot whatever the rank count
DATA_BYTES = 4 * MAX_SLOTS * ROW_B * MAX_INPUTS
STATS_BYTES = 2 * MAX_SLOTS * WORLD * 16  # [parity][slot][source rank]: one 16 B packet
BUF_BYTES = DATA_BYTES + STATS_BYTES
WORLDS = (4, 8)
EMPTY = -1
PUSH_MAX_ROWS = 2 * MAX_SLOTS  # two rows a slot, one per parity
NORMS = 4  # shared, branch, residual, shared slice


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


def _tree_sum(v):
    """Pairwise sum in index order (a power-of-two count)."""
    while len(v) > 1:
        v = [v[i] + v[i + 1] for i in range(0, len(v), 2)]
    return v[0]


def grid_for(m: int, pushed: bool = False) -> int:
    """Workgroups of an ``m``-row call: one row each up to 144 rows, then equal shares over at most 128 workgroups up
    to 576 rows, beyond that equal shares over at most ``MAX_SLOTS`` (fastest at 144-576 rows:
    ``benchmark_allreduce.py --rows-per-wg``). ``pushed``: never more than two rows each."""
    if m <= 144:
        return m
    per = 2 if pushed else -(-m // 128) if m <= 576 else -(-m // MAX_SLOTS)
    return -(-m // per)


def packet_offset(phase, par, slot, world, src, inp):
    """Byte offset of the (slot, source rank, input) slice in the mailbox set of ``phase`` (0, 1) and ``par``."""
    slice_b = ROW_B // world
    return (((phase * 2 + par) * MAX_SLOTS + slot) * world + src) * (MAX_INPUTS * slice_b) + inp * slice_b


@functools.cache
@launcher
def compile_allreduce_ergo_residual_rmsnorm(shared: bool, world: int = WORLD, combined: bool = False,
                                            pushed: bool = False):
    """``shared``: a second input (the shared expert's partial) is reduced and normalized into the branch.
    ``world``: the rank count (4 or 8). ``combined``: the owner normalizes the shared slice into the branch slice
    before phase 2 (module docstring). ``pushed``: the shared partials are in the mailboxes already."""
    assert world in WORLDS
    assert shared or not combined
    assert not pushed or (combined and world == 8)
    nin = 2 if shared else 1
    nrecv = 1 if combined else nin  # inputs that travel in phase 2
    name = f"allreduce_ergo_residual_rmsnorm_h8192_ranks{world}" + ("_shared" if shared else "") + (
        "_combined" if combined else "") + ("_pushed" if pushed else "")
    slice_t = POS // world  # packs of one rank's slice
    pack_step = NT // slice_t  # slices between a thread's two packs
    sw0, sw1 = slice_t // 64, 2 * slice_t // 64  # waves of the shared-slice reducers (combined)
    npk = nrecv * slice_t  # packs this rank sends in phase 2
    reps = NT // npk

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, NORMS * NWAVES, 16]
        stat: fx.Array[fx.Float32, WORLD, 16]
        own: fx.Array[fx.Int32, nin * slice_t * 4, 16]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        i32_m: fx.Int32,
        i32_g: fx.Int32,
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
        tx, g = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        l_part = fx.Int32(fx.ptrtoint(smem.part.ptr))
        l_own = fx.Int32(fx.ptrtoint(smem.own.ptr))
        inv_h = fx.Float32(1.0 / H)
        eps = i32_eps.bitcast(fx.Float32)
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))

        def pack(rsrc, o, mask=None, cm=0):
            return Vec(buffer_ops.buffer_load(rsrc, o, vec_width=4, dtype=fx.Int32, mask=mask, cache_modifier=cm))

        def at(addr, nbytes):
            return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

        bs = load_ptrs(arg_bufs, world)
        cr = at(arg_cnt, MAX_SLOTS * 4)
        e0 = fx.Int32(buffer_ops.buffer_load(cr, g, vec_width=1, dtype=fx.Int32, is_scalar=True))
        nrows = (i32_m - g + i32_g - 1) // i32_g
        mine = sel(i32_me, bs)
        rs_mine = at(mine, BUF_BYTES)
        empty = Vec.from_elements([fx.Int32(EMPTY)] * 4, fx.Int32)

        def mbox_load(off_bytes, ok):
            return pack(rs_mine, off_bytes // 4, ok, SYS)

        def mbox_store(off_bytes, v, ok):
            buffer_ops.buffer_store(v, rs_mine, off_bytes // 4, mask=ok, cache_modifier=SYS)

        def poll_all(addrs, oks):
            """The mailbox packets at ``addrs`` (those with ``oks``), re-read together until none holds an empty
            dword."""
            n = len(addrs)

            def snap():
                vs = [mbox_load(a, ok) for a, ok in zip(addrs, oks)]
                return Vec.from_elements([fx.Int32(v[k]) for v in vs for k in range(4)], fx.Int32)

            big = snap()
            while _any_empty(big, n):
                compiler_barrier()
                big = snap()
            return [Vec.from_elements([fx.Int32(big[4 * i + k]) for k in range(4)], fx.Int32) for i in range(n)]

        def block_sum(value, slot, w0=0, w1=NWAVES):
            """Sum over waves [w0, w1) of the per-thread ``value``: wave sums in LDS, added in wave order (one
            barrier; every thread calls it)."""
            part_lds = smem.part.ptr
            s = wave_sum_lane63(value)
            if lane == 63:
                part_lds[slot * NWAVES + wave] = s
            fx.gpu.barrier()
            a = lds_load16(l_part + slot * 32).bitcast(fx.Float32)
            b = lds_load16(l_part + slot * 32 + 16).bitcast(fx.Float32)
            return _tree_sum([a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]][w0:w1])

        sl = tx // slice_t  # slice of this thread's pack 0 (pack 1 lies in slice sl + pack_step)
        idx = tx - sl * slice_t
        ks = [sl + pack_step * p for p in range(PACKS)]
        off = [(tx + p * NT) * 4 for p in range(PACKS)]  # dword offsets of this thread's 16 B packs
        red_i = tx // slice_t  # reducer: input and pack of the own slice (tx < nin * slice_t)
        red_ok = tx < nin * slice_t

        def f32x8(rsrc, dw):
            lo = Vec(buffer_ops.buffer_load(rsrc, dw, vec_width=4, dtype=fx.Float32))
            hi = Vec(buffer_ops.buffer_load(rsrc, dw + 4, vec_width=4, dtype=fx.Float32))
            return [fx.Float32(lo[k]) for k in range(4)] + [fx.Float32(hi[k]) for k in range(4)]

        inputs = [arg_x, arg_s][:nin]

        def slot32(phase, par, src, inp):
            """Byte offset of the (slot, src, input) slice in the mailbox set of ``phase`` (0, 1) and ``par``."""
            return packet_offset(phase, par, g, world, src, inp)

        def send_p1(kk):
            """Phase 1 of the workgroup's row ``kk``: this rank's partial slices to their owners."""
            par_k = (e0 + kk) & 1
            row_k = g + kk * i32_g
            for i in range_constexpr(1 if pushed else nin):
                xrow = at(inputs[i] + fx.Int64(row_k) * ROW_B, ROW_B)
                for p in range_constexpr(PACKS):
                    v = pack(xrow, off[p])
                    if ks[p] != i32_me:
                        vstore(sel(ks[p], bs) + fx.Int64(slot32(0, par_k, i32_me, i) + idx * 16), _sendable(v))

        send_p1(fx.Int32(0))
        wr = [at(a, H * 4) for a in (arg_pw, arg_bc, arg_rc, arg_nw)]
        pw, bc, rc, nw = ([f32x8(w, off[p] * 2) for p in range_constexpr(PACKS)] for w in wr)
        if const_expr(shared):
            ssr = at(arg_ss, H * 4)
            if const_expr(combined):
                ss_own = f32x8(ssr, (i32_me * slice_t + idx) * 8)
            else:
                sscale = [f32x8(ssr, off[p] * 2) for p in range_constexpr(PACKS)]
        red_base = inputs[0]
        if const_expr(shared):
            red_base = (red_i == 0).select(arg_x, arg_s)

        for k in range(fx.Int32(0), nrows, fx.Int32(1)):
            row = g + k * i32_g
            stat_lds = smem.stat.ptr
            par = (e0 + k) & 1

            # the resets of row k - 1's mailboxes have landed before a peer can refill them (it does so only after
            # this rank's phase 1 of row k + 1)
            fx.rocdl.s_waitcnt(vmcnt=0)
            if k + 1 < nrows:
                send_p1(k + 1)
            rrow = at(arg_res + fx.Int64(row) * (H * 4), H * 4)
            resid = [f32x8(rrow, off[p] * 2) for p in range_constexpr(PACKS)]

            # the own slice: rank-order fp32 sum of the partials, one bf16 rounding (threads past the reducers load
            # nothing and store nothing)
            xr = at(red_base + fx.Int64(row) * ROW_B, ROW_B)
            own_ok = red_ok
            if const_expr(pushed):  # this rank's own shared partial is in the mailboxes too
                own = [i32_me == s for s in range(world)]
                roks = [red_ok & (i32_me != s) for s in range(world)]
                own_ok = red_ok & (red_i == 0)
                own, roks = [o & own_ok for o in own], [o | (red_ok & (red_i == 1)) for o in roks]
            own_part = pack(xr, (i32_me * slice_t + idx) * 4, own_ok)
            raddrs = [slot32(0, par, s, red_i) + idx * 16 for s in range(world)]
            if const_expr(not pushed):
                roks = [red_ok & (i32_me != s) for s in range(world)]
            got = poll_all(raddrs, roks)
            srcs = [(own[s] if pushed else i32_me == s).select(own_part, got[s]) for s in range(world)]
            lo = (srcs[0] << 16).bitcast(fx.Float32)
            hi = (srcs[0] & -65536).bitcast(fx.Float32)
            for s in range_constexpr(1, world):
                lo = lo + (srcs[s] << 16).bitcast(fx.Float32)
                hi = hi + (srcs[s] & -65536).bitcast(fx.Float32)
            red = Vec.from_elements([pk_bf16(lo[c], hi[c]) for c in range_constexpr(4)], fx.Int32)
            for s in range_constexpr(world):
                mbox_store(raddrs[s], empty, roks[s])
            fx.rocdl.s_waitcnt(vmcnt=0)  # the resets land before phase 2 lets the peers send the next phase 1
            if const_expr(not combined):
                if red_ok:
                    lds_store16(l_own + (red_i * slice_t + idx) * 16, red)
            else:
                is_s = red_ok & (red_i == 1)
                if is_s:
                    lds_store16(l_own + (slice_t + idx) * 16, red)
                ssq = fx.Float32(0.0)
                for v in _unpack8(red):
                    ssq = fx.math.fma(v, v, ssq)
                ssq = is_s.select(ssq, fx.Float32(0.0))

            if const_expr(combined):
                part = block_sum(ssq, 3, sw0, sw1)
                st_addr = DATA_BYTES + ((par * MAX_SLOTS + g) * WORLD + tx) * 16
                if (tx < world) & (tx != i32_me):
                    pkt = Vec.from_elements([part.bitcast(fx.Int32), fx.Int32(0), fx.Int32(0), fx.Int32(0)],
                                            fx.Int32)
                    vstore(sel(tx, bs) + fx.Int64(DATA_BYTES + ((par * MAX_SLOTS + g) * WORLD + i32_me) * 16),
                           _sendable(pkt))
                    got_s = poll_all([st_addr], [tx < world])[0]
                    mbox_store(st_addr, empty, tx < world)
                    stat_lds[tx] = fx.Int32(got_s[0]).bitcast(fx.Float32)
                if tx == i32_me:
                    stat_lds[tx] = part
                fx.gpu.barrier()  # the shared slice and the partial squared sums are in LDS
                if tx < slice_t:
                    tot = stat_lds[0]
                    for s in range_constexpr(1, world):
                        tot = tot + stat_lds[s]
                    r_s = rsq(tot * inv_h + eps)
                    sv = _unpack8(lds_load16(l_own + (slice_t + idx) * 16))
                    bv = _unpack8(red)
                    sh = _round_bf16([sv[c] * r_s * ss_own[c] for c in range(8)])
                    cb = _pack8([bv[c] + sh[c] for c in range(8)])
                    lds_store16(l_own + idx * 16, cb)
            fx.gpu.barrier()  # the reduced own slices are in LDS
            # phase 2 from LDS, the sends spread over all waves: thread t sends pack t % npk to the peers d with
            # d % reps == t // npk
            item = tx % npk
            q = tx // npk
            sv2 = _sendable(lds_load16(l_own + item * 16))
            for d in range_constexpr(world):
                if (i32_me != d) & (q == d % reps):
                    vstore(bs[d] + fx.Int64(slot32(1, par, i32_me, item // slice_t) + (item % slice_t) * 16), sv2)

            # phase 2: the other slices from their owners, then the boundary on the full row
            u = []
            for i in range_constexpr(nrecv):
                addrs = [slot32(1, par, ks[p], i) + idx * 16 for p in range(PACKS)]
                oks = [ks[p] != i32_me for p in range(PACKS)]
                got = poll_all(addrs, oks)
                for p in range_constexpr(PACKS):
                    mbox_store(addrs[p], empty, oks[p])
                own_d = lds_load16(l_own + (i * slice_t + idx) * 16)
                u.append([_unpack8(Vec.from_elements([(ks[p] == i32_me).select(fx.Int32(own_d[c]),
                                                                               fx.Int32(got[p][c]))
                                                      for c in range_constexpr(4)], fx.Int32))
                          for p in range_constexpr(PACKS)])
            b = u[0]
            if const_expr(shared and not combined):
                sq = fx.Float32(0.0)
                for p in range_constexpr(PACKS):
                    for v in u[1][p]:
                        sq = fx.math.fma(v, v, sq)
                r_s = rsq(block_sum(sq, 0) * inv_h + eps)
                nb = []
                for p in range_constexpr(PACKS):
                    sh = _round_bf16([u[1][p][c] * r_s * sscale[p][c] for c in range(8)])
                    nb.append(_round_bf16([b[p][c] + sh[c] for c in range(8)]))
                b = nb
            sq = fx.Float32(0.0)
            for p in range_constexpr(PACKS):
                for v in b[p]:
                    sq = fx.math.fma(v, v, sq)
            r_b = rsq(block_sum(sq, 1) * inv_h + eps)
            res = [[bc[p][c] * (b[p][c] * r_b * pw[p][c]) + rc[p][c] * resid[p][c] for c in range(8)]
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
                buffer_ops.buffer_store(_pack8([res[p][c] * r_r * nw[p][c] for c in range(8)]), nrow, off[p])

        if tx == 0:
            buffer_ops.buffer_store(e0 + nrows, cr, g)

    @flyc.jit
    def launch(
        i32_m: fx.Int32, i32_g: fx.Int32, i32_me: fx.Int32, arg_x: fx.Int64, arg_s: fx.Int64, arg_bufs: fx.Int64,
        arg_cnt: fx.Int64, arg_res: fx.Int64, arg_rout: fx.Int64, arg_pw: fx.Int64, arg_bc: fx.Int64,
        arg_rc: fx.Int64, arg_nw: fx.Int64, arg_ss: fx.Int64, arg_next: fx.Int64, i32_eps: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(i32_m, i32_g, i32_me, arg_x, arg_s, arg_bufs, arg_cnt, arg_res, arg_rout, arg_pw, arg_bc, arg_rc,
               arg_nw, arg_ss, arg_next, i32_eps).launch(grid=(fx.Int64(i32_g), 1, 1), block=(NT, 1, 1),
                                                         stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
