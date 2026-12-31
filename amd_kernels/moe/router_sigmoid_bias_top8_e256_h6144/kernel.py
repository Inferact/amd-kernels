# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Decode routing launch (up to ``MAX_M`` rows) for a rank that holds all 256 experts: gate GEMM, top-8, the expert
sort, the MXFP8 rows and their scales in sorted order, in one launch of 64-256 workgroups.

The GEMM, its parity-tagged hand-off and the top-8 are ``router_sigmoid_bias_top8_e256_h8192``'s: workgroup (tile,
K slice, row split) owns 64 experts x ``NBK`` 64-K blocks x 16 rows; wave w takes the 16 experts of fragment 4 tile + w;
the rows go HBM -> LDS by ``buffer_load ... lds``. Each workgroup stores its fp32 partials to slab [K slice, rows, 256]
with the call's parity in each word's lowest mantissa bit (rows past M repeat the last row, so a call overwrites every
word). Token t is taken by wave t % 4 of the t // 4-th workgroup of tiles 0-2, which publishes its 8 routes (id |
parity << 31, weight).

Tile-3 workgroups quantize their rows' K slice from the LDS tile (block b by wave b % 4) and zero the same columns of
the experts' accumulation buffer. Workgroup ``SORT_WG``, also a tile-3 one, then loads the published routes until all
carry the parity, counts them per (wave, 64-route chunk, expert) by the ballots of the 8 key bits, scans, writes the
sort and publishes each route's sorted row (row | parity << 31; every route slot of the row tier). The tile-3 workgroups
wait for the rows of their tokens and store the scale bytes they still hold at those rows.

A workgroup waits only after its own partials are stored, on work of the same launch: partials -> routes -> rows has no
cycle, and the workgroups that hold a compute unit while they wait leave room for the rest (at most 256 of 4 waves).
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .reference import E, H, NS, TOPK

NB = H // 64
MAX_M = 64
MAX_GRID = 256
SC1 = 0x10  # agent-scope (cross-XCD) stores and loads of the hand-off
KEY_BITS = (E - 1).bit_length()
SORT_WG = 3  # tile 3, K slice 0, row split 0: present in every grid
PAD_SLOT = TOPK << 24
NEG_LOG2E = -1.44269504088896340736
# 16-row fragments -> K slices (one row split a fragment, rounded up to a power of two): 4 tiles x K slices x splits
CONFIG = {1: 16, 2: 16, 3: 16, 4: 16}
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)
_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def config(mt: int):
    """(K slices, row splits, 64-K blocks a slice) of the ``mt``-fragment tier."""
    ks = CONFIG[mt]
    ms = 1 << (mt - 1).bit_length()
    assert NB % ks == 0 and 4 * ks * ms <= MAX_GRID
    return ks, ms, NB // ks


def _pub_offset(mt: int) -> int:
    ks, ms, _ = config(mt)
    return ks * ms * 16 * E * 4


def partial_bytes(mt: int) -> int:
    """The slabs, the published routes (id | parity << 31, weight), the published rows (row | parity << 31)."""
    return _pub_offset(mt) + mt * 16 * TOPK * 12


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _barrier():
    llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, pred))


def _popc(m):
    lo = fx.math.ctpop(m.to(fx.Int32)).to(fx.Int32)
    hi = fx.math.ctpop((m >> 32).to(fx.Int32)).to(fx.Int32)
    return fx.Int32(lo) + fx.Int32(hi)


def _below(mask, base):
    """The set bits of ``mask`` below this lane, plus ``base`` (v_mbcnt)."""
    r = _rocdl_ods.mbcnt_lo(T.i32, _raw(mask.to(fx.Int32)), _raw(fx.Int32(base)))
    return fx.Int32(_rocdl_ods.mbcnt_hi(T.i32, _raw((mask >> 32).to(fx.Int32)), r))


def _wave_incl_scan(x):
    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(_rocdl_ods.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _dpp(v, ctrl):
    """DPP move; a lane without a source reads 0 (the identity of the unsigned max)."""
    return fx.Uint32(_rocdl_ods.update_dpp(T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True))


def _key(f):
    """Order-preserving unsigned key of an fp32 (0 below every finite value's key)."""
    b = f.bitcast(fx.Int32)
    return fx.Uint32(b ^ ((b >> 31) | fx.Int32(-(2**31))))


def _readlane(v, lane):
    return fx.Int32(fx.rocdl.readlane(T.i32, fx.Int32(v), fx.Int32(lane)))


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(x * fx.Float32(NEG_LOG2E)))


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8_bf16(old, packed, scale, hi):
    """v_cvt_scalef32_pk_fp8_bf16: the two bf16 of ``packed`` / ``scale`` -> 2 e4m3 into a half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    bf = ir.VectorType.get([2], ir.BF16Type.get())
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.bf16",
                              [llvm.bitcast(ty, _raw(old)), llvm.bitcast(bf, _raw(fx.Int32(packed))), _raw(scale),
                               fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


def _pk_umax16(a, b):
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    r = llvm.call_intrinsic(ty, "llvm.umax.v2i16", [llvm.bitcast(ty, _raw(a)), llvm.bitcast(ty, _raw(b))], [], [])
    return fx.Int32(llvm.bitcast(T.i32, r))


def _umax(a, b):
    return (fx.Uint32(a) > fx.Uint32(b)).select(fx.Int32(a), fx.Int32(b))


@functools.cache
@launcher
def compile_route(mt: int, block_m: int, zero: bool = True, sort: bool = True):
    """The routing of ``16 (mt - 1) < M <= 16 mt`` rows with the sort in ``block_m``-row blocks; ``zero``: also zero the
    experts' bf16 accumulation buffer; ``sort=False``: only the top-8 and the row-major MXFP8 rows (nothing published,
    no sort, no sorted scales, ``block_m`` ignored)."""
    assert sort or not zero
    KS, MS, NBK = config(mt)
    SR = MS * 16
    G = 4 * KS * MS
    SLOTS = mt * 16 * TOPK  # published routes of a call
    shift = block_m.bit_length() - 1
    CPW = -(-(SLOTS // 64) // 4)  # 64-route chunks a wave sorts
    TS = E + 1
    TAB = 4 * CPW * TS
    PUB = _pub_offset(mt)

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, NBK * 2048, 16]
        bias: fx.Array[fx.Float32, E, 16]
        tab: fx.Array[fx.Int32, TAB, 16]
        first: fx.Array[fx.Int32, E, 16]
        misc: fx.Array[fx.Int32, 4, 16]

    name = (f"moe_route_e{E}_h{H}_top{TOPK}_mt{mt}_bm{block_m}_ks{KS}" if sort else
            f"moe_route_e{E}_h{H}_top{TOPK}_mt{mt}_ks{KS}_nosort") + ("_z" if zero else "")

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_flags: fx.Int64,
               arg_xq: fx.Int64, arg_xs: fx.Int64, arg_ss: fx.Int64, arg_zero: fx.Int64, arg_tw: fx.Int64,
               arg_tid: fx.Int64, arg_sid: fx.Int64, arg_swt: fx.Int64, arg_eid: fx.Int64, arg_nv: fx.Int64,
               i32_m: fx.Int32, i32_scale: fx.Int32, i32_rows: fx.Int32):
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8
        tile = bid % 4
        kz = (bid // 4) % KS
        row0 = bid // (4 * KS) * 16
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        flags = buffer_ops.create_buffer_resource_from_addr(arg_flags, num_records_bytes=MAX_GRID * 4)
        tag = fx.Int32(buffer_ops.buffer_load(flags, bid, vec_width=1, dtype=fx.Int32, cache_modifier=SC1 | 1)) + 1
        par = tag & 1

        # rows -> LDS: two 8-row DMAs a 64-K block, even blocks by waves 0-1, odd ones by waves 2-3
        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (H * 2))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 2)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        half = wave % 2
        for b in range_constexpr(NBK):
            if wave // 2 == b % 2:
                row = row0 + half * 8 + r8
                row = (row < i32_m).select(row, i32_m - 1)
                src = row * (H * 2) + ((lane % 8) ^ ((r8 // 2) + half * 4)) * 16
                dd = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + b * 2048 + half * 1024))
                lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(dd)))
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    xr, lp, fx.Int32(16).ir_value(), fx.Int32(src).ir_value(),
                    fx.Int32((kz * NBK + b) * 128).ir_value(), fx.Int32(0).ir_value(), aux=aux_x)
        ef = 4 * tile + wave
        wv = [[Vec(buffer_ops.buffer_load(wr, (((ef * NS + (kz * NBK + b) * 2 + kk) * 1024 + lane * 16) // 4),
                                          vec_width=4, dtype=fx.Int32, cache_modifier=2))
               for kk in range_constexpr(2)] for b in range_constexpr(NBK)]
        if tx < E:
            br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            smem.bias.ptr[tx] = fx.Float32(buffer_ops.buffer_load(br, tx, vec_width=1, dtype=fx.Float32))
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        _barrier()

        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16 for kk in range_constexpr(2)]

        def rd(b, kk):
            return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + b * 2048 + rd_off[kk]), alignment=16))

        acc = Vec.filled(4, 0.0, fx.Float32)
        for b in range_constexpr(NBK):
            for kk in range_constexpr(2):
                acc = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                    Vec.make_type(4, fx.Float32),
                    [wv[b][kk].bitcast(fx.BFloat16), rd(b, kk).bitcast(fx.BFloat16), acc, 0, 0, 0]))
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=PUB)
        pub = buffer_ops.create_buffer_resource_from_addr(arg_part + fx.Int64(PUB), num_records_bytes=SLOTS * 8)
        rows = buffer_ops.create_buffer_resource_from_addr(arg_part + fx.Int64(PUB + SLOTS * 8),
                                                           num_records_bytes=SLOTS * 4)
        v = acc.bitcast(fx.Int32)
        v = Vec.from_elements([(fx.Int32(v[e]) & fx.Int32(-2)) | par for e in range_constexpr(4)], fx.Int32)
        buffer_ops.buffer_store(v, pr, ((kz * SR + row0 + l16) * E + ef * 16 + g * 4) * 4, offset_is_bytes=True,
                                cache_modifier=SC1)
        buffer_ops.buffer_store(tag, flags, bid, mask=tx == 0, cache_modifier=SC1)

        if tile == 3:
            xqr = buffer_ops.create_buffer_resource_from_addr(arg_xq, num_records_bytes=i32_m * H)
            xsr = buffer_ops.create_buffer_resource_from_addr(arg_xs, num_records_bytes=i32_m * NS)
            zr = buffer_ops.create_buffer_resource_from_addr(arg_zero, num_records_bytes=i32_m * (H * 2))
            qrow = row0 + l16
            qok = qrow < i32_m
            # wave w quantizes blocks w, w + 4, ..: the same code for every wave (a block past the slice is masked)
            NQ = -(-NBK // 4)
            exps = []
            for q in range_constexpr(NQ):
                b = q * 4 + wave
                bok = b < NBK
                bs = bok.select(b, fx.Int32(0))
                blk = kz * NBK + bs
                es = []
                for kk in range_constexpr(2):
                    xw = rd(bs, kk)
                    mags = [fx.Int32(xw[j]) & fx.Int32(0x7FFF7FFF) for j in range_constexpr(4)]
                    mx = _pk_umax16(_pk_umax16(mags[0], mags[1]), _pk_umax16(mags[2], mags[3]))
                    mx = _umax(mx & 0xFFFF, (mx >> 16) & 0xFFFF)
                    for sh in (16, 32):
                        mx = _umax(mx, mx.shuffle_xor(sh, 64))
                    e = _e8m0((mx << 16).bitcast(fx.Float32))
                    scale = (e << 23).bitcast(fx.Float32)
                    lo = _fp8_bf16(_fp8_bf16(fx.Int32(0), xw[0], scale, False), xw[1], scale, True)
                    hi = _fp8_bf16(_fp8_bf16(fx.Int32(0), xw[2], scale, False), xw[3], scale, True)
                    col = blk * 64 + kk * 32 + g * 8
                    buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), xqr, qrow * H + col,
                                            offset_is_bytes=True, mask=qok & bok)
                    if const_expr(zero):
                        buffer_ops.buffer_store(Vec.filled(4, 0, fx.Int32), zr, (qrow * H + col) * 2,
                                                offset_is_bytes=True, mask=qok & bok)
                    es.append(e)
                buffer_ops.buffer_store((es[0] | (es[1] << 8)).to(fx.Int16), xsr, qrow * NS + blk * 2,
                                        offset_is_bytes=True, mask=qok & bok & (g == 0))
                exps.append((bok, blk, es))
            if const_expr(sort):
                if bid == SORT_WG:
                    # every route of the call (polled until each carries the parity), in route order, padded to block_m
                    routes = i32_m * TOPK
                    sid = buffer_ops.create_buffer_resource_from_addr(arg_sid, num_records_bytes=i32_rows * 4)
                    swt = buffer_ops.create_buffer_resource_from_addr(arg_swt, num_records_bytes=i32_rows * 4)
                    rk = [fx.Int32(0)] * CPW
                    rw = [fx.Int32(0)] * CPW
                    stale = fx.Int32(1)
                    while stale != 0:
                        bad = fx.Int32(0)
                        nk, nw = [], []
                        for c in range_constexpr(CPW):
                            rt = (wave * CPW + c) * 64 + lane
                            inside = rt < routes
                            rv = Vec(buffer_ops.buffer_load(pub, rt * 2, vec_width=2, dtype=fx.Int32, mask=inside,
                                                            cache_modifier=SC1 | 1))
                            idw = fx.Int32(rv[0])
                            bad = bad | inside.select(((idw >> 31) & 1) ^ par, fx.Int32(0))
                            nk.append(idw & 0x7FFFFFFF)
                            nw.append(fx.Int32(rv[1]))
                        rk = nk
                        rw = nw
                        stale = _popc(_ballot(bad != 0))
                        fx.rocdl.s_sleep(1)
                    # per (wave, chunk, expert) route counts, an exclusive scan over (wave, chunk) per expert, then each
                    # route's row = expert start + routes of the expert in earlier chunks + earlier lanes of its chunk
                    tab = smem.tab.ptr
                    for j in range_constexpr(-(-TAB // 256)):
                        if tx + 256 * j < TAB:
                            tab[tx + 256 * j] = 0
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    _barrier()
                    sm = []
                    for c in range_constexpr(CPW):
                        r = (wave * CPW + c) * 64 + lane
                        k = rk[c]
                        loc = r < routes
                        same = _ballot(loc)
                        for bit in range(KEY_BITS):
                            on = ((k >> bit) & 1) != 0
                            bb = _ballot(on)
                            same = same & on.select(bb, ~bb)
                        n = _popc(same)
                        sm.append((r, k, loc, same))
                        last = n - 1 == _below(same, fx.Int32(0))
                        tab[(wave * CPW + c) * TS + (loc & last).select(k, fx.Int32(E))] = n
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    _barrier()
                    # lane tx owns expert tx
                    run = fx.Int32(0)
                    for j in range_constexpr(4 * CPW):
                        t = fx.Int32(tab[j * TS + tx])
                        tab[j * TS + tx] = run
                        run = run + t
                    padded = (run + (block_m - 1)) & ~(block_m - 1)
                    end = _wave_incl_scan(padded)
                    if lane == 63:
                        smem.misc.ptr[wave] = end
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    _barrier()
                    nv = fx.Int32(0)
                    base = fx.Int32(0)
                    for j in range_constexpr(4):
                        t = fx.Int32(smem.misc.ptr[j])
                        base = base + (wave > j).select(t, fx.Int32(0))
                        nv = nv + t
                    end = end + base
                    start = end - padded
                    smem.first.ptr[tx] = start
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    _barrier()
                    for c in range_constexpr(CPW):
                        r, k, loc, same = sm[c]
                        ks_ = loc.select(k, fx.Int32(0))
                        row = _below(same, fx.Int32(smem.first.ptr[ks_]) + fx.Int32(tab[(wave * CPW + c) * TS + ks_]))
                        tok = r // TOPK
                        buffer_ops.buffer_store((row & 0x7FFFFFFF) | (par << 31), rows, r, mask=r < SLOTS,
                                                cache_modifier=SC1)
                        buffer_ops.buffer_store(tok | ((r - tok * TOPK) << 24), sid, row, mask=loc)
                        buffer_ops.buffer_store(rw[c], swt, row, mask=loc)
                    # the expert's padding rows: up to 3 single rows to a multiple of 4, then 4 rows a store
                    lo = start + run
                    al = (lo + 3) & ~3
                    padw = i32_m | PAD_SLOT
                    pad4 = Vec.from_elements([padw] * 4, fx.Int32)
                    zero4 = Vec.filled(4, 0, fx.Int32)
                    for s in range_constexpr(3):
                        buffer_ops.buffer_store(padw, sid, lo + s, mask=lo + s < al)
                        buffer_ops.buffer_store(fx.Int32(0), swt, lo + s, mask=lo + s < al)
                    for s in range_constexpr(block_m // 4):
                        pp = al + 4 * s
                        buffer_ops.buffer_store(pad4, sid, pp * 4, offset_is_bytes=True, mask=pp < end)
                        buffer_ops.buffer_store(zero4, swt, pp * 4, offset_is_bytes=True, mask=pp < end)
                    er = buffer_ops.create_buffer_resource_from_addr(arg_eid, num_records_bytes=(i32_rows >> shift) * 4)
                    for s in range_constexpr(-(-mt * 16 // block_m)):  # a token takes an expert at most once
                        bb = (start >> shift) + s
                        buffer_ops.buffer_store(fx.Int32(tx), er, bb, mask=bb < (end >> shift))
                    nr = buffer_ops.create_buffer_resource_from_addr(arg_nv, num_records_bytes=8)
                    buffer_ops.buffer_store(Vec.from_elements([nv, i32_m], fx.Int32), nr, 0, mask=tx == 0)

            if const_expr(sort):
                # lane (g, l16) stores the scale bytes of routes (row0 + l16, g) and (row0 + l16, g + 4)
                ss_bytes = ((i32_rows + 31) & ~31) * NS  # whole 32-row tiles
                ssr = buffer_ops.create_buffer_resource_from_addr(arg_ss, num_records_bytes=ss_bytes)
                token = row0 + l16
                tok_ok = token < i32_m
                dst = [fx.Int32(0)] * 2
                stale = fx.Int32(1)
                while stale != 0:
                    bad = fx.Int32(0)
                    nd = []
                    for s in range_constexpr(2):
                        rwd = fx.Int32(buffer_ops.buffer_load(rows, token * TOPK + g + 4 * s, vec_width=1,
                                                              dtype=fx.Int32, mask=tok_ok, cache_modifier=SC1 | 1))
                        bad = bad | tok_ok.select(((rwd >> 31) & 1) ^ par, fx.Int32(0))
                        nd.append(rwd & 0x7FFFFFFF)
                    dst = nd
                    stale = _popc(_ballot(bad != 0))
                    fx.rocdl.s_sleep(1)
                for bok, blk, es in exps:
                    for kk in range_constexpr(2):
                        y = blk * 2 + kk
                        yo = (y // 8) * 256 + (y % 4) * 64 + (y % 8) // 4 * 2
                        for s in range_constexpr(2):
                            x = dst[s]
                            xo = (x // 32) * (NS * 32) + (x % 16) * 4 + (x % 32) // 16
                            buffer_ops.buffer_store(es[kk].to(fx.Int8), ssr, xo + yo, offset_is_bytes=True,
                                                    mask=tok_ok & bok)
        else:
            # with the sort, every token slot of the tier publishes (so a call rewrites every word the sort may poll);
            # only the first M write the outputs
            c = (bid // 4) * 3 + tile
            if c < 4 * mt:
                tok = c * 4 + wave
                live = tok < i32_m
                stale = fx.Int32(1)
                qacc = Vec.filled(4, 0.0, fx.Float32)
                while stale != 0:
                    parts = [Vec(buffer_ops.buffer_load(pr, ((s * SR + tok) * E + 4 * lane), vec_width=4,
                                                        dtype=fx.Int32, cache_modifier=SC1 | 1))
                             for s in range_constexpr(KS)]
                    bad = fx.Int32(0)
                    tot = None
                    for s in range_constexpr(KS):
                        for e in range_constexpr(4):
                            bad = bad | (fx.Int32(parts[s][e]) ^ tag)
                        pw = Vec.from_elements([fx.Int32(parts[s][e]) & fx.Int32(-2) for e in range_constexpr(4)],
                                               fx.Int32).bitcast(fx.Float32)
                        tot = pw if tot is None else tot + pw
                    qacc = tot
                    stale = _popc(_ballot((bad & 1) != 0))
                    fx.rocdl.s_sleep(1)
                bv = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(fx.Int32(fx.ptrtoint(smem.bias.ptr)) + lane * 16),
                                   alignment=16))
                sg = [_sigmoid(fx.Float32(qacc[j])) for j in range_constexpr(4)]
                key = [_key(sg[j] + fx.Float32(bv[j])) for j in range_constexpr(4)]
                sel_id, sel_s = [], []
                for k in range_constexpr(TOPK):
                    # the lane's best (lowest j among equals), the wave max by a DPP tree (lane 63), the lowest lane
                    # holding it
                    best = key[0]
                    bj = fx.Int32(0)
                    for j in range_constexpr(1, 4):
                        up = key[j] > best
                        best = up.select(key[j], best)
                        bj = up.select(fx.Int32(j), bj)
                    mx = best
                    for ctrl in DPP_TREE:
                        r = _dpp(mx, ctrl)
                        mx = (r > mx).select(r, mx)
                    mx = fx.Uint32(_readlane(mx, 63))
                    first = fx.Int32(fx.math.cttz(_ballot(best == mx)).to(fx.Int32))
                    wj = _readlane(bj, first)
                    sel_id.append(first * 4 + wj)
                    sj = sg[0]
                    for j in range_constexpr(1, 4):
                        sj = (wj == j).select(sg[j], sj)
                    sel_s.append(fx.Int32(_readlane(sj.bitcast(fx.Int32), first)).bitcast(fx.Float32))
                    for j in range_constexpr(4):
                        key[j] = ((lane == first) & (wj == j)).select(fx.Uint32(0), key[j])
                total = sel_s[0]
                for k in range_constexpr(1, TOPK):
                    total = total + sel_s[k]
                mul = i32_scale.bitcast(fx.Float32) / total
                ow = sel_s[0] * mul
                oi = sel_id[0]
                for k in range_constexpr(1, TOPK):
                    ow = (lane == k).select(sel_s[k] * mul, ow)
                    oi = (lane == k).select(sel_id[k], oi)
                ob = i32_m * (TOPK * 4)
                twr = buffer_ops.create_buffer_resource_from_addr(arg_tw, num_records_bytes=ob)
                tir = buffer_ops.create_buffer_resource_from_addr(arg_tid, num_records_bytes=ob)
                keep = live & (lane < TOPK)
                buffer_ops.buffer_store(ow, twr, tok * TOPK + lane, mask=keep)
                buffer_ops.buffer_store(oi, tir, tok * TOPK + lane, mask=keep)
                if const_expr(sort):
                    buffer_ops.buffer_store(Vec.from_elements([oi | (par << 31), ow.bitcast(fx.Int32)], fx.Int32),
                                            pub, (tok * TOPK + lane) * 8, offset_is_bytes=True, mask=lane < TOPK,
                                            cache_modifier=SC1)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_bias: fx.Int64, arg_part: fx.Int64, arg_flags: fx.Int64,
               arg_xq: fx.Int64, arg_xs: fx.Int64, arg_ss: fx.Int64, arg_zero: fx.Int64, arg_tw: fx.Int64,
               arg_tid: fx.Int64, arg_sid: fx.Int64, arg_swt: fx.Int64, arg_eid: fx.Int64, arg_nv: fx.Int64,
               i32_m: fx.Int32, i32_scale: fx.Int32, i32_rows: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_bias, arg_part, arg_flags, arg_xq, arg_xs, arg_ss, arg_zero, arg_tw, arg_tid, arg_sid,
               arg_swt, arg_eid, arg_nv, i32_m, i32_scale, i32_rows).launch(grid=(G, 1, 1), block=(256, 1, 1),
                                                                            stream=stream)

    return launch
