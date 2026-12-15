# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The local experts' sort of prefill-size calls (``reference.sort_reference``), two launches after the routing.

``compile_count``: one workgroup per tile of ``TT`` tokens counts the tile's routes per local expert into ``CNT``
[tiles, 32] (the prefill router launch writes the same table itself and skips it). ``compile_scatter``: one workgroup
per tile sums the table (every expert's total and the routes of the tiles before its own), scans the padded totals
into each expert's first row, and its wave 0 places the tile's routes in route order: per 64-route chunk, a ballot per
expert gives each route its rank among the chunk's routes of that expert (``mbcnt``), on top of the running count. The
order is the reference's (stable by route), so every output word is a pure function of the top-8. Each workgroup also
writes the padding rows of the experts ``e`` with ``e % tiles == tile``, a share of the rows past the last block and
of the block experts.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .reference import NE, TOPK

TT = 64  # tokens of a tile
RT = TT * TOPK  # routes of a tile
THREADS = 256
KEY_BITS = (NE - 1).bit_length()
TG = THREADS // (NE // 4)  # tile groups the table sum is split over


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, pred))


def _popc(m):
    lo = fx.math.ctpop(m.to(fx.Int32)).to(fx.Int32)
    hi = fx.math.ctpop((m >> 32).to(fx.Int32)).to(fx.Int32)
    return fx.Int32(lo) + fx.Int32(hi)


def _below(mask, base):
    """The set bits of ``mask`` below this lane, plus ``base`` (v_mbcnt)."""
    r = _rocdl_ops.mbcnt_lo(T.i32, _raw(mask.to(fx.Int32)), _raw(fx.Int32(base)))
    return fx.Int32(_rocdl_ops.mbcnt_hi(T.i32, _raw((mask >> 32).to(fx.Int32)), r))


_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def _wave_incl_scan(x):
    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(_rocdl_ops.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _lds_atomic_add(ptr, value):
    return fx.Int32(llvm.AtomicRMWOp(llvm.AtomicBinOp.add, ptr.llvm_ptr, fx.Int32(value).ir_value(),
                                     llvm.AtomicOrdering.monotonic, syncscope="workgroup", alignment=4).result)


def _rsrc(addr, nbytes):
    return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


@functools.cache
@launcher
def compile_count():
    """Per tile: ``CNT[tile, e]`` = the tile's routes of local expert ``e``."""

    @fx.struct
    class Shared:
        cnt: fx.Array[fx.Int32, NE + 1]

    @flyc.kernel(name=f"moe_route_count_e{NE}_top{TOPK}_t{TT}", known_block_size=[THREADS, 1, 1])
    def kernel(arg_ids: fx.Int64, arg_cnt: fx.Int64, i32_n: fx.Int32, i32_eoff: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        cnt = smem.cnt.ptr
        tx = fx.thread_idx.x
        tile = fx.Int32(fx.block_idx.x)
        routes = i32_n * TOPK
        idr = _rsrc(arg_ids, routes * 4)
        if tx < NE + 1:
            cnt[tx] = 0
        fx.gpu.barrier()
        for j in range_constexpr(RT // THREADS):
            r = tile * RT + j * THREADS + tx
            e = fx.Int32(buffer_ops.buffer_load(idr, r, vec_width=1, dtype=fx.Int32, mask=r < routes)) - i32_eoff
            local = (r < routes) & (e >= 0) & (e < NE)
            _lds_atomic_add(cnt + local.select(e, fx.Int32(NE)), 1)
        fx.gpu.barrier()
        cr = _rsrc(arg_cnt, (tile + 1) * (NE * 4))
        buffer_ops.buffer_store(fx.Int32(cnt[tx % NE]), cr, tile * NE + tx, mask=tx < NE)

    @flyc.jit
    def launch(arg_ids: fx.Int64, arg_cnt: fx.Int64, i32_n: fx.Int32, i32_eoff: fx.Int32, i32_tiles: fx.Int32,
               stream: fx.Stream):
        kernel(arg_ids, arg_cnt, i32_n, i32_eoff).launch(grid=(i32_tiles, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@functools.cache
@launcher
def compile_scatter(block_m: int, skel: int = 0):
    """The sort of ``reference.sort_reference`` from the top-8 and the per-tile counts (module docstring)."""
    shift = block_m.bit_length() - 1
    assert 1 << shift == block_m

    @fx.struct
    class Shared:
        tot: fx.Array[fx.Int32, TG * NE]
        bef: fx.Array[fx.Int32, TG * NE]
        base: fx.Array[fx.Int32, NE + 1]  # next row of the tile's routes of each expert (a spare slot)
        first: fx.Array[fx.Int32, NE]  # first row of each expert
        count: fx.Array[fx.Int32, NE]
        bend: fx.Array[fx.Int32, NE]  # inclusive block end of each expert
        nv: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=f"moe_route_scatter_e{NE}_top{TOPK}_t{TT}_bm{block_m}" + (f"_skel{skel}" if skel else ""), known_block_size=[THREADS, 1, 1])
    def kernel(arg_ids: fx.Int64, arg_w: fx.Int64, arg_cnt: fx.Int64, arg_sid: fx.Int64, arg_swt: fx.Int64,
               arg_eid: fx.Int64, arg_nv: fx.Int64, i32_n: fx.Int32, i32_eoff: fx.Int32, i32_tiles: fx.Int32,
               i32_ms: fx.Int32, i32_nb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        tile = fx.Int32(fx.block_idx.x)
        routes = i32_n * TOPK
        cr = _rsrc(arg_cnt, i32_tiles * (NE * 4))
        sid = _rsrc(arg_sid, i32_ms * 4)
        swt = _rsrc(arg_swt, i32_ms * 4)
        # the tile's routes first, so their latency hides under the table sum
        idr = _rsrc(arg_ids, routes * 4)
        wr = _rsrc(arg_w, routes * 4)
        rk, rw = [], []
        for c in range_constexpr(RT // 64):
            r = tile * RT + c * 64 + lane
            rk.append(fx.Int32(buffer_ops.buffer_load(idr, r, vec_width=1, dtype=fx.Int32, mask=r < routes)))
            rw.append(fx.Int32(buffer_ops.buffer_load(wr, r, vec_width=1, dtype=fx.Int32, mask=r < routes)))
        # thread (tg, q) sums experts 4 q .. 4 q + 3 of the tiles tg, tg + 32, ..
        q = tx % (NE // 4)
        tg = tx // (NE // 4)
        tot = [fx.Int32(0)] * 4
        bef = [fx.Int32(0)] * 4
        t = tg
        while t < i32_tiles:
            t2 = t + TG
            c1 = Vec(buffer_ops.buffer_load(cr, t * NE + 4 * q, vec_width=4, dtype=fx.Int32))
            c2 = Vec(buffer_ops.buffer_load(cr, t2 * NE + 4 * q, vec_width=4, dtype=fx.Int32, mask=t2 < i32_tiles))
            b1 = t < tile
            b2 = t2 < tile
            for j in range_constexpr(4):
                tot[j] = tot[j] + fx.Int32(c1[j]) + fx.Int32(c2[j])
                bef[j] = bef[j] + b1.select(fx.Int32(c1[j]), fx.Int32(0)) + b2.select(fx.Int32(c2[j]), fx.Int32(0))
            t = t + 2 * TG
        for j in range_constexpr(4):
            smem.tot.ptr[tg * NE + 4 * q + j] = tot[j]
            smem.bef.ptr[tg * NE + 4 * q + j] = bef[j]
        fx.gpu.barrier()
        if wave == 0:
            le = lane % NE
            ct = fx.Int32(0)
            cb = fx.Int32(0)
            for g in range_constexpr(TG):
                ct = ct + fx.Int32(smem.tot.ptr[g * NE + le])
                cb = cb + fx.Int32(smem.bef.ptr[g * NE + le])
            ct = (lane < NE).select(ct, fx.Int32(0))
            padded = (ct + (block_m - 1)) & ~(block_m - 1)
            end = _wave_incl_scan(padded)
            if lane < NE:
                smem.base.ptr[lane] = end - padded + cb
                smem.first.ptr[lane] = end - padded
                smem.count.ptr[lane] = ct
                smem.bend.ptr[lane] = end >> shift
            if lane == 63:
                smem.nv.ptr[0] = end
        fx.gpu.barrier()
        nv = fx.Int32(smem.nv.ptr[0])
        if (wave == 0) & (skel & 1 == 0):
            # the lanes of a chunk with this lane's expert: the AND of the 5 key-bit ballots (or their complements);
            # the lane of the expert's last route in the chunk advances the expert's next row
            nxt = smem.base.ptr
            for c in range_constexpr(RT // 64):
                r = tile * RT + c * 64 + lane
                k = rk[c] - i32_eoff
                loc = (r < routes) & (k >= 0) & (k < NE)
                same = _ballot(loc)
                for bit in range_constexpr(KEY_BITS):
                    bb = _ballot(((k >> bit) & 1) != 0)
                    same = same & (((k >> bit) & 1) != 0).select(bb, ~bb)
                ks = loc.select(k, fx.Int32(NE))
                row = _below(same, fx.Int32(nxt[ks]))
                last = _popc(same) - 1 == _below(same, fx.Int32(0))
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                nxt[(loc & last).select(ks, fx.Int32(NE))] = row + 1
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                tok = r // TOPK
                buffer_ops.buffer_store(tok | ((r - tok * TOPK) << 24), sid, row, mask=loc)
                buffer_ops.buffer_store(rw[c], swt, row, mask=loc)
        # padding rows of the experts this tile owns
        for q in range_constexpr(NE if not skel & 2 else 0):
            if q % i32_tiles == tile:
                lo = fx.Int32(smem.first.ptr[q]) + fx.Int32(smem.count.ptr[q])
                hi = fx.Int32(smem.bend.ptr[q]) << shift
                pr = lo + tx
                buffer_ops.buffer_store(i32_n, sid, pr, mask=pr < hi)
                buffer_ops.buffer_store(fx.Int32(0), swt, pr, mask=pr < hi)
        rr = nv + tile * THREADS + tx
        while rr < i32_ms:
            buffer_ops.buffer_store(i32_n, sid, rr)
            buffer_ops.buffer_store(fx.Int32(0), swt, rr)
            rr = rr + i32_tiles * THREADS
        er = _rsrc(arg_eid, i32_nb * 4)
        bends = [fx.Int32(smem.bend.ptr[k]) for k in range_constexpr(NE)]
        b = tile * THREADS + tx
        while b < i32_nb:
            cntb = fx.Int32(0)
            for k in range_constexpr(NE):
                cntb = cntb + (bends[k] <= b).select(fx.Int32(1), fx.Int32(0))
            buffer_ops.buffer_store((cntb < NE - 1).select(cntb, fx.Int32(NE - 1)), er, b)
            b = b + i32_tiles * THREADS
        if tile == 0:
            nr = _rsrc(arg_nv, 4)
            buffer_ops.buffer_store(nv, nr, 0, mask=tx == 0)

    @flyc.jit
    def launch(arg_ids: fx.Int64, arg_w: fx.Int64, arg_cnt: fx.Int64, arg_sid: fx.Int64, arg_swt: fx.Int64,
               arg_eid: fx.Int64, arg_nv: fx.Int64, i32_n: fx.Int32, i32_eoff: fx.Int32, i32_tiles: fx.Int32,
               i32_ms: fx.Int32, i32_nb: fx.Int32, stream: fx.Stream):
        kernel(arg_ids, arg_w, arg_cnt, arg_sid, arg_swt, arg_eid, arg_nv, i32_n, i32_eoff, i32_tiles, i32_ms,
               i32_nb).launch(grid=(i32_tiles, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch
