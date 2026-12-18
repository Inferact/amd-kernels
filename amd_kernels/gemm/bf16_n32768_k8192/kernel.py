# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""bf16 [M, 8192] x bf16 [32768, 8192]^T -> bf16 or fp32 [M, 32768], fp32 accumulate (the TP8 lm_head vocabulary
shard).

Tiles: the 2048 16-row vocabulary groups go to ``tiles`` workgroups of 2048 / tiles groups (256 tiles: 8 groups, one
CU round; 512 tiles: 4 groups, two workgroups per CU); weight wave w (of 4) takes the groups w, w + 4, ... of its tile.
With ``mh`` 2 the workgroup has 8 waves: wave w takes the groups of w % 4 and the M fragments of half w // 4. A
workgroup covers ``16 mt mh`` rows; the M tiles of one vocabulary tile run back to back on one XCD (workgroup b runs
on XCD b % 8), so the weight tile is re-read from L2.

Data path: per 64-K block, both operands go HBM / L2 -> LDS by asynchronous ``buffer_load ... lds`` into a ring of R
slots; one slot = the tile's weight fragments + the activation fragments, 2 KB each (16 rows x 128 B). One DMA moves 8
rows x a 128-byte line; lane l writes bytes [16 l, 16 l + 16) of its 1 KB, and the global piece it fetches is
XOR-swizzled so that the MFMA lane (row l16, K group g) reads its 16 bytes conflict-free. Before block b + 1 each wave
waits for its own DMAs (vmcnt) and its LDS reads (lgkmcnt 0), one ``s_barrier``, then refills slot b (block b + R).
Half-block software pipeline: the ds_reads of (b, K half 1) overlap the MFMAs of (b, half 0), those of (b + 1, half
0) the MFMAs of (b, half 1) (v_mfma_f32_16x16x32_bf16, K ascending). Weight loads are non-temporal: the shard (537 MB)
streams through.

Weight layout ``shuf`` (load time, bit-exact permutation): [2048 groups, 128 K blocks, 16 rows, 64 K], so every DMA
reads 1 KB in one piece; ``row`` is the checkpoint's row-major shard.

Every output element is one wave's fp32 sum in K order (no split-K, no atomics), stored as is (``f32``) or rounded
once to bf16.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from .reference import K, N

G16 = N // 16  # 2048 16-row groups
NB = K // 64  # 128 K blocks
W_CM = 2  # nt
LDS_MAX = 160 * 1024


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _sb():
    fx.rocdl.sched_barrier(0)


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def ring_depth(tiles: int, mt: int, msplit: int) -> int:
    """Ring slots that fit the LDS (one slot = (groups + activation fragments) x 2 KB), at most 4."""
    slot = (G16 // tiles + mt * msplit) * 2048
    return min(4, LDS_MAX // slot)


def compile_bf16_gemm_n32768_k8192(mt: int, shuf: int, msplit: int = 1, tiles: int = 256, ring: int = 0,
                                   nsplit: int = 4, il: int = 0, f32: int = 0):
    NG = G16 // tiles  # groups per tile
    assert NG % nsplit == 0
    NRW = NG // nsplit  # groups per wave
    MT, SHUF, MS, NS, F32 = mt, shuf, msplit, nsplit, f32
    NWT = NS * MS
    MTT = MT * MS
    R = ring or ring_depth(tiles, MT, MS)
    TM = 16 * MTT
    WD = NG * 2  # weight DMAs per block
    assert WD % NWT == 0
    WPW = WD // NWT
    XD = MTT * 2  # activation DMAs per block
    XPW = (XD + NWT - 1) // NWT
    PER = WPW + XPW  # DMAs per wave per block
    SLOT = (NG + MTT) * 2048
    LDS = R * SLOT
    assert 1 <= MT and LDS <= LDS_MAX and R >= 2 and (R - 1) * PER <= 63, (LDS, R, PER)

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]

    name = (f"bf16_gemm_n32768_k8192_t{tiles}_n{NS}_m{MS}_tm{TM}_r{R}" + ("_shuf" if SHUF else "_row")
            + (f"_il{il}" if il else "") + ("_f32" if F32 else ""))

    @flyc.kernel(name=name, known_block_size=[64 * NWT, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_y: fx.Int64, i32_m: fx.Int32, i32_mtiles: fx.Int32,
               i32_ldy: fx.Int32):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave_all = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wave = wave_all % NS
        mhalf = wave_all // NS
        xcd = bid % 8
        j = bid // 8
        t = (j // i32_mtiles) * 8 + xcd
        m0 = (j % i32_mtiles) * TM
        n0 = t * (16 * NG)
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8

        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (K * 2))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=N * K * 2)
        yr = buffer_ops.create_buffer_resource_from_addr(arg_y, num_records_bytes=i32_m * i32_ldy * 4)
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        w_src, w_dst = [], []
        for qd in range_constexpr(WPW):
            dw = wave_all + qd * NWT
            rn = dw // 2
            jj = dw % 2
            pc = (lane % 8) ^ ((r8 // 2) + jj * 4)
            if const_expr(SHUF):
                off = (n0 // 16 + rn) * (K * 32) + (jj * 8 + r8) * 128 + pc * 16
            else:
                off = (n0 + rn * 16 + jj * 8 + r8) * (K * 2) + pc * 16
            w_src.append(off)
            w_dst.append((rn * 2 + jj) * 1024)
        x_src, x_dst = [], []
        for i in range_constexpr(XPW):
            d = wave_all + i * NWT
            d = (d < XD).select(d, fx.Int32(XD - 1))  # spare DMAs repeat the last one (same bytes, same place)
            jx = d % 2
            row = m0 + (d // 2) * 16 + jx * 8 + r8
            row = (row < i32_m).select(row, i32_m - 1)  # rows past M read the last row; never stored
            px = (lane % 8) ^ ((r8 // 2) + jx * 4)
            x_src.append(row * (K * 2) + px * 16)
            x_dst.append((NG * 2 + d) * 1024)
        aux_w = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), W_CM)
        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

        def issue(rs, dst, src, b, soff, aux):
            d = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (b % R) * SLOT + dst))
            lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(d)))
            _rocdl_ods.raw_ptr_buffer_load_async_lds(
                rs, lp, fx.Int32(16).ir_value(), fx.Int32(src).ir_value(),
                fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(), aux=aux)

        def dma(b):
            for q in range_constexpr(WPW):
                issue(wr, w_dst[q], w_src[q], b, b * (2048 if SHUF else 128), aux_w)
            for q in range_constexpr(XPW):
                issue(xr, x_dst[q], x_src[q], b, b * 128, aux_x)

        wpos = [wave + i * NS for i in range_constexpr(NRW)]
        r8r = l16 % 8
        hh = l16 // 8
        rd_off = [hh * 1024 + (r8r * 8 + ((kk * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16 for kk in range_constexpr(2)]

        def rd(b, pos, kk):
            p = _lds_ptr(lds_base + (b % R) * SLOT + pos * 2048 + rd_off[kk])
            return Vec(llvm.load(T.vec(4, T.i32), p, alignment=16)).bitcast(fx.BFloat16)

        acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(MT)] for _ in range_constexpr(NRW)]

        def read_ops(b, kk):
            return ([rd(b, wpos[i], kk) for i in range_constexpr(NRW)],
                    [rd(b, NG + mhalf * MT + m, kk) for m in range_constexpr(MT)])

        def mfmas(ops):
            wv, xv = ops
            for i in range_constexpr(NRW):
                for m in range_constexpr(MT):
                    acc[i][m] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                        Vec.make_type(4, fx.Float32), [wv[i], xv[m], acc[i][m], 0, 0, 0]))

        def barrier():
            llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)

        def mfmas_il(ops, reads):
            """The MFMAs of ``ops`` with the LDS reads ``reads`` (thunks) issued one per ``il`` MFMAs."""
            wv, xv = ops
            got = []
            n = 0
            for i in range_constexpr(NRW):
                for m in range_constexpr(MT):
                    if n % il == 0 and len(got) < len(reads):
                        got.append(reads[len(got)]())
                        fx.rocdl.sched_group_barrier(0x100, 1, 0)
                    acc[i][m] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                        Vec.make_type(4, fx.Float32), [wv[i], xv[m], acc[i][m], 0, 0, 0]))
                    fx.rocdl.sched_group_barrier(0x008, 1, 0)
                    n += 1
            while len(got) < len(reads):
                got.append(reads[len(got)]())
            return got

        def read_thunks(b, kk):
            return ([lambda i=i: rd(b, wpos[i], kk) for i in range_constexpr(NRW)]
                    + [lambda m=m: rd(b, NG + mhalf * MT + m, kk) for m in range_constexpr(MT)])

        def split(vals):
            return vals[:NRW], vals[NRW:]

        for b in range_constexpr(R):
            dma(b)
        _sb()
        fx.rocdl.s_waitcnt(vmcnt=(R - 1) * PER)
        barrier()
        _sb()
        ops_a = read_ops(0, 0)
        for b in range_constexpr(NB):
            _sb()
            if const_expr(il):
                ops_b = split(mfmas_il(ops_a, read_thunks(b, 1)))
            else:
                ops_b = read_ops(b, 1)
                _sb()
                mfmas(ops_a)
            _sb()
            if b + 1 < NB:
                fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NB - 1) - (b + 1)) * PER)
                barrier()
                _sb()
                if const_expr(il):
                    if b + R < NB:
                        dma(b + R)
                    _sb()
                    ops_a = split(mfmas_il(ops_b, read_thunks(b + 1, 0)))
                else:
                    ops_a = read_ops(b + 1, 0)
                    _sb()
                    if b + R < NB:
                        dma(b + R)
                    _sb()
                    mfmas(ops_b)
            else:
                mfmas(ops_b)

        for i in range_constexpr(NRW):
            rn = wave + i * NS
            n = n0 + rn * 16 + g * 4
            for m in range_constexpr(MT):
                r = m0 + (mhalf * MT + m) * 16 + l16
                if const_expr(F32):
                    buffer_ops.buffer_store(acc[i][m], yr, r * i32_ldy + n, mask=r < i32_m)
                else:
                    pk = acc[i][m].to(fx.BFloat16).bitcast(fx.Int32)
                    buffer_ops.buffer_store(pk, yr, r * i32_ldy + n // 2, mask=r < i32_m)

    @flyc.jit
    def launch_bf16_gemm_n32768_k8192(arg_x: fx.Int64, arg_w: fx.Int64, arg_y: fx.Int64, i32_m: fx.Int32,
                                      i32_mtiles: fx.Int32, i32_ldy: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_y, i32_m, i32_mtiles, i32_ldy).launch(
            grid=(tiles * i32_mtiles, 1, 1), block=(64 * NWT, 1, 1), stream=stream)

    return launch_bf16_gemm_n32768_k8192
