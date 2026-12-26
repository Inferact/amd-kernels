# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed-expert kernels of a gate-only ReLU² MoE with a per-expert output RMSNorm: MXFP8 activations x MXFP4 weights
on the native gfx950 scaled MFMA, H 8192, I 4096, E 32, top 8. Adapted from ``moe/mxfp4_h5120_i2304_e48_top6``:
gate-only GEMM1 with ReLU², an unweighted GEMM2 and a normalizing combine.

Rows arrive sorted by expert in blocks of ``bm`` rows (``compile_sort``); a block never mixes experts, a padding row
names token ``n_tokens`` and loads zeros. ``compile_gemm1``: a workgroup owns ``bm`` rows x ``tn`` intermediate
columns, one wave owns ``16 * ni`` columns with their whole quant groups (gate-only weights in the non-gated layout,
two 16-column tiles per scale word); the ``kw`` K-waves sum their FP32 partials through LDS in rank order, then ReLU²
in FP32 and the MXFP8 quant are written as e4m3 codes and e8m0 scales of the sorted row (16-row blocks, per K step one
word of four scales per row). ``compile_gemm2``: a workgroup owns ``bm`` rows x ``tn`` columns over the whole K and
writes ``bf16(y)`` to the (token, slot) row through a bf16 LDS tile, so every output element has one writer.
``compile_combine`` normalizes each of a token's 8 slots with its expert's scale (``bf16(y * rstd * scale)``, rstd
over the slot's whole row) and sums them, route-weighted, in slot order.

The K loops: the weights go straight into VGPRs (one 1 KB fragment per wave and 16 columns), the activation rows
through an LDS ring by async DMA, the activation scales through LDS (one DMA per tile), the next step's loads are
issued between the MFMAs of this one, and the next row tile's fragment is read under the MFMAs of this one. ``nwv`` 8
runs two waves per SIMD. The local expert count ``ne`` (default 32, up to ``NE_MAX``) only sizes counters and tables.

w2 in the row layout (``w2r``, ``host.w2_shuffled_to_rows_``): per expert and ``W2R_SLICE``-column slice, one
``W2R_SLICE / 2``-byte row per intermediate index, the 8-byte halves of each 16-byte chunk swapped on rows with bit
``W2R_SWAP_BIT`` set. GEMM2's weights then reach LDS by async DMA through a ring and the MFMAs through transposing reads
(``ds_read_b64_tr_b4``), which give the shuffled layout's operands in its K order, so the outputs are the same bits;
the swap keeps those reads free of bank conflicts. In the fused launch up to 256 tokens, GEMM2 also skips w2's rows
that ReLU² zeroes: a GEMM1 tile writes its block's live mask (a bit per intermediate column with a nonzero code in some
row of the block) write-through before its ready count, and a GEMM2 tile turns the weight DMA of each dead K row into
an out-of-range load with the same instructions. That LDS slot keeps stale finite codes, which multiply exact zeros.
With the skip, a GEMM2 workgroup also reads each activation row once: its waves DMA two K steps at a time into a second,
``A_STAGES``-stage LDS ring under the weight ring's marks and barriers, where each wave would otherwise load all of it.

``compile_experts`` runs the three in one launch: workgroups [0, N1) are GEMM1 tiles, then GEMM2 tiles, then
``COMBINE_WGS`` combine workgroups of ``cw`` tokens, so a GEMM2 tile starts on the CUs GEMM1 leaves while its last
tiles run. A GEMM1 workgroup stores its rows write-through and counts itself in its block's ready counter; a GEMM2
tile waits for its block's counter before it loads the rows, the weights are in flight meanwhile; a combine workgroup
waits for every GEMM2 tile. Up to ``COMBINE_SPLIT_TOKENS`` tokens, a GEMM2 tile also stores each of its rows' sum of
squares over its columns (write-through, after the slot rows), and ``COMBINE_SPLIT`` combine workgroups per token each
normalize a share of the columns with the rstd those sums give, so no workgroup streams a whole token's slots twice.
With ``routed`` a token's one combine workgroup reads only its routed slots and holds their rows between the square sums
and the normalize pass (``_combine_routed_tile``). The counters (``READY``) only order work, every output element has
one writer, and the last consumer of a counter resets it for the next call. Deadlock-free: a workgroup only waits for
workgroups of lower ids, and each XCD dispatches its workgroups in id order. An expert with several blocks loads its
weights cached (``hot``), so that blocks running at the same time share them in L2; a lone block streams them
non-temporally.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

H, I, E, TOPK = 8192, 4096, 32, 8  # E: the tuned default of the local expert count (EPLB: up to NE_MAX)
NE_MAX = 64  # the sort's wave scan holds 64 experts (one per lane); routes elsewhere count in slot NE_MAX
KT1, KT2 = H // 128, I // 128  # 128-K MFMA steps of GEMM1 / GEMM2
A_STAGES = 3  # GEMM2's activation ring beside the weight ring (``a_ring``), two K steps a stage
THREADS = 256
SC1 = 16  # cache policy bit: device-scope (write-through) stores
READY_STRIDE = 256  # bytes between two blocks' counters (ready count, then consumer count)
COMBINE_WGS = 256  # combine workgroups of the fused launch: one per CU, each with ``cw`` tokens (cw * 256 >= tokens)
COMBINE_SPLIT = 4  # combine workgroups per token up to COMBINE_SPLIT_TOKENS tokens
COMBINE_HELD = 4  # slot rows ``_combine_routed_tile`` keeps in registers
COMBINE_SPLIT_TOKENS = 40
SSQ_COLS = 128  # columns per square sum of a slot row (``row_ssq``), whatever GEMM2's tile width
W2R_SLICE, W2R_SWAP_BIT = 1024, 5  # w2's row layout (module docstring)
assert COMBINE_SPLIT_TOKENS * COMBINE_SPLIT <= COMBINE_WGS


def max_blocks(n_tokens: int, block_m: int, ne: int = E) -> int:
    """Bound on the row blocks of ``n_tokens`` tokens: every active expert pads by < ``block_m`` rows."""
    pairs = n_tokens * TOPK
    return pairs // block_m + min(ne, pairs)


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


_ALU_CROSSES = 0x406  # sched_barrier mask: VALU, SALU, transcendental may cross (VMEM, LDS, MFMA keep source order)


def _mfma(a, b, acc, sa, sb, byte, *, w_first):
    """Scaled 16x16x128 MFMA, FP4 weights x FP8 activations. ``w_first``: the weights are operand A
    (output ``[weight column, row]``); ``byte`` picks the weight scale's byte (op_sel)."""
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    cbsz, blgp = (4, 0) if w_first else (0, 4)
    op_a, op_b = (byte, 0) if w_first else (0, byte)
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
        T.vec(4, T.f32),
        [_raw(a), _raw(b), _raw(c), cbsz, blgp, op_a, _raw(sa), op_b, _raw(sb)],
    )
    fx.rocdl.sched_barrier(_ALU_CROSSES)
    return r


def _hold(xs):
    """Scheduling fence between the last MFMA and the epilogue that reads the accumulators."""
    fx.rocdl.sched_barrier(0)
    return list(xs)


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _load8(rsrc, off, soff, plane=64):
    """K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q) of a 128-K step (lane group q) as one 8-dword MFMA operand: the
    FP8 operand layout of the scaled MFMA, which pairs with the FP4 operand's K [32 q, 32 q + 32). ``plane``: bytes
    between the two 16-byte halves."""
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _load_u8(rsrc, off, soff):
    """One activation-scale byte for this lane, zero-extended by the load itself: no VALU between the load and its
    MFMA, so the compiler cannot place a wait for it right behind the load."""
    from flydsl._mlir.dialects import arith

    v = buffer_ops.buffer_load(rsrc, off, vec_width=1, dtype=ir.IntegerType.get_signless(8), soffset_bytes=soff)
    return fx.Int32(arith.extui(T.i32, _raw(v)))


def _dma(rsrc, lds_addr, voff, soff, aux=0):
    """Async ``buffer_load ... lds``: 16 bytes per lane into LDS at the wave-uniform ``lds_addr`` + 16 * lane; the
    caller closes the stage with ``asyncmark`` and waits with ``wait_asyncmark``. ``aux``: cache policy bits."""
    lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))))
    fx.rocdl.raw_ptr_buffer_load_async_lds(rsrc, lds.result, fx.Int32(16).ir_value(), fx.Int32(voff).ir_value(),
                                           fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(),
                                           aux=convert_to_mlir_attr(aux))


def _lds_tr4(addr):
    """``ds_read_b64_tr_b4``: in each 16-lane group, lane ``p`` names a row of 16 nibbles; lane ``l`` gets nibble ``l``
    of the group's 16 rows (row ``p`` in nibble ``p``)."""
    from flydsl._mlir.dialects import rocdl

    return Vec(rocdl.ds_read_tr4_b64_(T.vec(2, T.i32), _lds_ptr(addr, 0)))


def _lds_load8(base, lo_off, hi_off):
    """Two 16-byte LDS reads as one 8-dword MFMA operand."""
    lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, lo_off), alignment=16))
    hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, hi_off), alignment=16))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _relu2(g):
    r = (g > fx.Float32(0)).select(g, fx.Float32(0))
    return r * r


def _e8m0(amax):
    """e8m0 exponent of ceil_pow2(amax / 448), floored at 1; 255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [old_v, fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


def _lds_atomic_add_i32(ptr, value):
    """``old = *ptr; *ptr += value`` on an LDS i32 pointer (workgroup scope)."""
    return fx.Int32(llvm.AtomicRMWOp(
        llvm.AtomicBinOp.add, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
        syncscope="workgroup", alignment=4).result)


_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def _wave_incl_scan(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(rocdl.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _tensor_addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _atomic_agent(op, addr, value):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    ptr = fx.inttoptr(ptr_ty, fx.Int64(addr))
    return fx.Int32(llvm.AtomicRMWOp(op, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
                                     syncscope="agent", alignment=4).result)


def _poll(addr):
    """Thread 0's first read of the counter at ``addr`` (device scope; the other lanes' out-of-range offset drops
    theirs), issued before the tile's loads so its latency overlaps them: ``_await`` consumes it."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                                        [_raw(fx.Int32(0)), _raw(rsrc), _raw(off), _raw(fx.Int32(0)),
                                         _raw(fx.Int32(SC1))], [], []))


@flyc.jit
def _await(addr, need, got, nap=2):
    """Thread 0 spins from the first read ``got`` until the counter reaches ``need`` (every producer stored its rows
    write-through, then counted); the workgroup waits at a barrier. No acquire fence: no load of this launch touched
    the producers' lines before the wait."""
    if fx.thread_idx.x == 0:
        while got < need:
            fx.rocdl.s_sleep(nap)
            got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
    fx.gpu.barrier()


@flyc.jit
def _retire(addr, consumers):
    """A consumer's last act: counts itself at ``addr + 4``; the last of ``consumers`` resets both words to 0 for the
    next call (every consumer has passed its wait, and no producer is left)."""
    if fx.thread_idx.x == 0:
        old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)


@flyc.jit
def _retire_block(addr, consumers, done):
    """A GEMM2 tile's last act: counts itself at ``addr + 4``; the last of the block's ``consumers`` resets both words
    and counts the block at ``done``."""
    if fx.thread_idx.x == 0:
        old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
        if old == consumers - 1:
            _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
            _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
            _atomic_agent(llvm.AtomicBinOp.add, done, 1)


@flyc.jit
def _signal(addr):
    """Count this workgroup at the counter ``addr``: its stores retire first."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        _atomic_agent(llvm.AtomicBinOp.add, addr, 1)


@functools.cache
def _gemm1_tile(*, kw, pf, bm, ni, nbuf, signal=False, nwv=4, ne=E, hot=False, ks=1, afull=False, mask_out=False,
                rotate=False):
    """The GEMM1 tile body ``tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb, ready)`` of workgroup
    ``rb`` (``base`` its LDS), and its columns per workgroup and LDS bytes. ``nbuf`` > 0: the activation rows of the
    block stream through an ``nbuf``-stage LDS ring by async DMA (gathered by token, written in MFMA fragment order)
    and every wave reads them from there (``kw`` 1). ``signal``: write-through stores, counted at ``ready``. ``nwv``
    waves per workgroup (8: two waves per SIMD, ``bm`` >= 64). ``hot``: an expert with several blocks loads its weights
    cached, so that the blocks running at the same time share them in L2. ``ks``: 128-K steps per ring stage (one
    barrier per stage). ``afull``: a DMA slot holds 8 whole 128-byte row segments (one cache line each) with the
    16-byte chunks of row ``r`` (in its 16-row tile) rotated by ``chunk ^ (r >> 1)``, so the fragment reads stay free of
    bank conflicts; otherwise a slot holds 16 rows x 64 bytes (two slots per line). ``rotate``: workgroup ``rb`` runs
    column tile ``(rb + expert) & (I / tn - 1)`` of its block (``I / tn`` is a power of two, so the mask wraps)."""
    assert ks == 1 or nbuf > 0 and bm >= 32
    assert not afull or nbuf > 0 and bm >= 32
    # mask_out: the block's live mask, one dword per 32 columns after the ``rows`` x 4096 codes of ``Q``
    assert not mask_out or (bm == 16 and signal)
    assert kw in (1, 2, 4) and bm in (16, 32, 64, 128) and ni in (2, 4, 8) and (nbuf == 0 or kw == 1 and bm >= 32)
    assert nwv == 4 or bm >= 64 and nbuf > 0 and kw == 1
    nw = nwv // kw
    tn, kt, mr = nw * 16 * ni, KT1 // kw, bm // 16
    assert kt % 2 == 0 and I % tn == 0  # one weight-scale word covers two K steps
    assert not rotate or (I // tn) & (I // tn - 1) == 0
    sag = 4 if kt % 4 == 0 else 2  # K steps per activation-scale load
    nacc = mr * ni
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    pitch = bm * 128 * ks  # one ring stage: bm rows x ks 128-K steps
    sc_rounds = -(-(-(-(bm * (H // 32)) // 1024)) // nwv)  # DMA rounds of the block's scale tile (bm rows x 256 B)
    lds = max(4 * nacc * 64 * 16 if kw > 1 else 0, nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0), 16)
    st_kw = {"cache_modifier": SC1} if signal else {}

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb, ready):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        mb, nb = rb // (I // tn), rb % (I // tn)
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
        e_raw = fx.Int32(EIDS[mb])  # read beside NV and the neighbours' ids, used below them
        if const_expr(hot):
            e_prev = fx.Int32(EIDS[(mb > 0).select(mb - 1, mb)])
            e_next = fx.Int32(EIDS[(mb + 1 < nmb).select(mb + 1, mb)])
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))
        if const_expr(rotate):
            nb = (nb + expert) & (I // tn - 1)

        def run(wcm):
                col = nb * tn + nk * 16 * ni
                ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
                sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
                wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=I * H // 2,
                                                       base_byte_offset=fx.Int64(expert) * (I * H // 2))
                ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=ne * I * (H // 32))
                qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * I)
                ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
                if const_expr(mask_out):
                    mskr = buffer_ops.create_buffer_resource_from_addr(_raw(_tensor_addr(Q) + fx.Int64(rows) * I),
                                                                       num_records_bytes=nmb * (I // 32) * 4)
                tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(mr)]
                ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
                sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
                wd = [((col // 16 + j) * KT1 * 1024 + q16 * 256 + l16 * 16) // 4 + kk * kt * 256
                      for j in range_constexpr(ni)]
                swd = [((expert * (I // 32) + (col // 16 + j) // 2) * (KT1 // 2)) * 64 + q16 * 16 + l16
                       + kk * (kt // 2) * 64 for j in range_constexpr(ni)]
                if const_expr(nbuf):
                    # DMA slot d of a stage: row tile d // 2, K half d % 2; this wave issues d = wave + nwv j
                    dma_src = []
                    for j in range_constexpr(2 * mr // nwv):
                        d = wave + nwv * j
                        if const_expr(afull):
                            r16 = (d % 2) * 8 + lane // 8
                            t_d = fx.Int32(IDS[mb * bm + (d // 2) * 16 + r16]) & 0xFFFFFF
                            dma_src.append(t_d * H + ((lane % 8) ^ (r16 >> 1)) * 16)
                        else:
                            t_d = fx.Int32(IDS[mb * bm + (d // 2) * 16 + l16]) & 0xFFFFFF
                            dma_src.append(t_d * H + (d % 2) * 64 + q16 * 16)

                    # scale tile DMA: lane chunk n = (nwv q + wave) * 64 + lane of 16 B is chunk n // bm (4 K steps) of
                    # row n % bm, so that 16 rows' words of one K step sit in 16 different bank quads (chunks past the
                    # tile read a valid row and land in the padding)
                    sc_src = []
                    for q in range_constexpr(sc_rounds):
                        n = (wave + nwv * q) * 64 + lane
                        r = n % bm
                        c = n // bm
                        c = (c < H // 32 // 16).select(c, fx.Int32(H // 32 // 16 - 1))
                        t_r = fx.Int32(IDS[mb * bm + r]) & 0xFFFFFF
                        sc_src.append(t_r * (H // 32) + c * 16)

                    def issue(t):
                        for h in range_constexpr(ks):
                            for j in range_constexpr(2 * mr // nwv):
                                _dma(ar, base + (t % nbuf) * pitch + h * (bm * 128) + (wave + nwv * j) * 1024,
                                     dma_src[j], (t * ks + h) * 128)
                        if const_expr(t == 0):
                            for q in range_constexpr(sc_rounds):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, sc_src[q], 0)
                        fx.rocdl.asyncmark()

                sav = [None] * mr  # the activation scales of `sag` K steps: one load per row tile
                sbv = [None]  # the weight scales of 2 K steps: one load per column tile

                def load_vec(k):
                    if const_expr(nbuf):
                        aa = None
                    else:
                        aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                    sa = None
                    if const_expr(not nbuf):
                        sa = [_load_u8(sr, sd[mi] * 4 + q16, k * 4) for mi in range_constexpr(mr)]
                    bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024,
                                                 cache_modifier=wcm) for j in range_constexpr(ni)]
                    if const_expr(k % 2 == 0):
                        sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                         soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                    return aa, sa, bb, sbv[0]

                def lds_sa(k):
                    return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((k // 4) * bm + mi * 16 + l16) * 16
                                                                + (k % 4) * 4), alignment=4)) >> (q16 * 8)) & 255
                            for mi in range_constexpr(mr)]

                def load_pieces(k):
                    """The loads of ``load_vec(k)`` as callables, issued one by one between the MFMAs of a step."""
                    bb = [None] * ni
                    pcs = []
                    for j in range_constexpr(ni):
                        def load_b(j=j):
                            bb[j] = buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32,
                                                           soffset_bytes=k * 1024, cache_modifier=wcm)
                        pcs.append(load_b)
                    if const_expr(k % 2 == 0):
                        def load_sb():
                            sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                             soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                        pcs.append(load_sb)

                    def finish():
                        return None, None, bb, sbv[0]

                    return pcs, finish

                acc = [[None] * ni for _ in range(mr)]
                if const_expr(apipe):

                    if const_expr(afull):
                        lane_row = (l16 // 8) * 1024 + (l16 % 8) * 128
                        lo_off = lane_row + ((q16 ^ (l16 >> 1)) * 16)
                        hi_off = lane_row + (((q16 + 4) ^ (l16 >> 1)) * 16)
                    else:
                        lo_off, hi_off = lane * 16, 1024 + lane * 16

                    def lds_frag(k, mi):
                        st = base + ((k // ks) % nbuf) * pitch + (k % ks) * (bm * 128)
                        return _lds_load8(st, (mi * 2) * 1024 + lo_off, (mi * 2) * 1024 + hi_off)

                    for t in range_constexpr(nbuf - 1):
                        issue(t)
                    ring = [load_vec(k) for k in range_constexpr(pf)]
                    nst = kt // ks
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, nst - 1))
                    fx.gpu.barrier()
                    nxt = lds_frag(0, 0)
                    issue(nbuf - 1)
                    for k in range_constexpr(kt):
                        _, _, bb, sb = ring.pop(0)
                        sa = lds_sa(k)
                        pcs, finish = load_pieces(k + pf) if k + pf < kt else ([], None)
                        gap = max(1, (mr * ni) // max(len(pcs), 1))  # MFMAs between two of the next step's loads
                        n_mfma = 0
                        for mi in range_constexpr(mr):
                            cur = nxt
                            # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                            # k + 1's first, once its stage is in LDS (every wave is done reading step k - 1's)
                            if const_expr(mi + 1 < mr):
                                nxt = lds_frag(k, mi + 1)
                            elif const_expr(k + 1 < kt and (k + 1) % ks != 0):
                                nxt = lds_frag(k + 1, 0)
                            elif const_expr(k + 1 < kt):
                                u = k // ks
                                fx.rocdl.wait_asyncmark(min(nbuf - 2, nst - 2 - u))
                                fx.rocdl.s_waitcnt(lgkmcnt=0)
                                fx.gpu.barrier()
                                nxt = lds_frag(k + 1, 0)
                                if const_expr(u + nbuf < nst):
                                    issue(u + nbuf)
                            for j in range_constexpr(ni):
                                if len(pcs) > 0 and n_mfma % gap == 0:  # the next step's loads, spread over the MFMAs
                                    pcs.pop(0)()
                                n_mfma += 1
                                acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                                   w_first=True)
                        for _ in range_constexpr(len(pcs)):
                            pcs.pop(0)()
                        if finish is not None:
                            ring.append(finish())
                else:
                    if const_expr(nbuf):
                        for t in range_constexpr(nbuf - 1):
                            issue(t)
                    ring = [load_vec(k) for k in range_constexpr(pf)]
                    for k in range_constexpr(kt):
                        if const_expr(nbuf):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1 - k))
                            fx.gpu.barrier()
                        if const_expr(k + pf < kt):
                            ring.append(load_vec(k + pf))
                        aa, sa, bb, sb = ring.pop(0)
                        if const_expr(nbuf):
                            sa = lds_sa(k)
                            st = base + (k % nbuf) * pitch
                            aa = [_lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)
                                  for mi in range_constexpr(mr)]
                            if const_expr(k + nbuf - 1 < kt):
                                issue(k + nbuf - 1)
                        for mi in range_constexpr(mr):
                            for j in range_constexpr(ni):
                                acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                                   w_first=True)
                flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
                if const_expr(kw > 1):
                    for j in range_constexpr(nacc):
                        llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * nacc + j) * 64 + lane) * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                if kk == 0:
                    vals = [Vec(v) for v in flat]
                    for k in range_constexpr(1, kw):
                        for j in range_constexpr(nacc):
                            other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(
                                base, (((nk + k * nw) * nacc + j) * 64 + lane) * 16), alignment=16))
                            vals[j] = vals[j] + other
                    for mi in range_constexpr(mr):
                        rblk = mb * mr + mi
                        for g in range_constexpr(ni // 2):
                            y = [[_relu2(fx.Float32(vals[mi * ni + 2 * g + t][v])) for v in range_constexpr(4)]
                                 for t in range_constexpr(2)]
                            amax = fx.math.absf(y[0][0])
                            for t in range_constexpr(2):
                                for v in range_constexpr(4):
                                    z = fx.math.absf(y[t][v])
                                    amax = (amax > z).select(amax, z)
                            for sh in range_constexpr(2):
                                z = amax.shuffle_xor(16 << sh, 64)
                                amax = (amax > z).select(amax, z)
                            e = _e8m0(amax)
                            scale = (e << 23).bitcast(fx.Float32)
                            nz = fx.Int32(0)
                            for t in range_constexpr(2):
                                pk = _fp8(fx.Int32(0), y[t][0], y[t][1], scale, False)
                                pk = _fp8(pk, y[t][2], y[t][3], scale, True)
                                if const_expr(mask_out):
                                    # column 16 t + 4 q16 + b of the 32-column group: code byte b of this lane's row
                                    for b in range_constexpr(4):
                                        live = ((pk >> (8 * b)) & 0x7F) != fx.Int32(0)
                                        nz = nz | (live.select(fx.Int32(1), fx.Int32(0)) << (q16 * 4 + (16 * t + b)))
                                c16 = col // 16 + 2 * g + t  # 16-column tile
                                off = (rblk * (KT2 * 2048) + (c16 // 8) * 2048 + ((c16 % 8) // 4) * 1024
                                       + ((c16 % 4) * 16 + l16) * 16 + q16 * 4)
                                buffer_ops.buffer_store(pk, qr, off // 4, mask=tok[mi] < m, **st_kw)
                            sg = col // 32 + g
                            s_off = rblk * (KT2 * 64) + (sg // 4) * 64 + l16 * 4 + sg % 4
                            buffer_ops.buffer_store(e.to(fx.Int8), ss, s_off,
                                                    offset_is_bytes=True, mask=(tok[mi] < m) & (q16 == 0), **st_kw)
                            if const_expr(mask_out):
                                for sh in range_constexpr(6):  # OR over the block's 16 rows and the 4 lane groups
                                    nz = nz | nz.shuffle_xor(1 << sh, 64)
                                buffer_ops.buffer_store(nz, mskr, rblk * (I // 32) + sg, mask=lane == 0, **st_kw)
                if const_expr(signal):
                    _signal(ready + fx.Int64(mb) * READY_STRIDE)

        if mb * bm < nr:
            if const_expr(hot):
                has_prev = (mb > 0) & (e_prev == e_raw)
                has_next = ((mb + 1) * bm < nr) & (e_next == e_raw)
                if has_prev | has_next:
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, tn, lds


@functools.cache
def _gemm2_tile(*, tn, bm, pf, nbuf, signal=0, rows_out=False, combine=True, hot=False, nwv=4, ne=E, sorted_out=False,
                row_ssq=False, w2r=0, nbw=3, skip=False, rotate=False):
    """The GEMM2 tile body ``tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb, ready, done)`` of
    workgroup ``rb`` and its LDS bytes. ``nbuf`` > 0: the intermediate rows stream through an ``nbuf``-stage LDS ring
    by async DMA. ``signal`` = GEMM1's tiles per block (> 0): the tile waits for them at ``ready`` after its weight
    loads are in flight, stores write-through and, with ``combine``, counts its block at ``done``. ``rows_out``: the
    row's output goes to row ``token`` (its input row) instead of slot ``token * 8 + slot``. ``nwv`` waves per
    workgroup (8: two waves per SIMD, ``bm`` >= 64, ``tn`` 256). ``sorted_out``: the output row is the sorted row
    (``OUT`` ``[rows, 8192]``, addressed per block from a 64-bit base), and ``done`` is the address of the fp32 square
    sums ``[rows, 8192 / tn]`` of each row's bf16 values over this tile's columns. ``row_ssq``: the same square sums
    per slot row (one per ``SSQ_COLS`` columns), written through after the ``m * 8`` slot rows of ``OUT``.
    ``rotate``: workgroup ``rb`` runs column tile ``(rb + expert) & (8192 / tn - 1)`` of its block (a mask: ``tn`` is
    a power of two).

    ``w2r`` 1: w2's codes in the row layout (module docstring), the scales shuffled as for ``w2r`` 0. Each 128-K step's
    ``128 x tn / 2`` bytes go through an ``nbw``-stage LDS ring (the same DMA count on every path); the 16-byte chunks
    of a K row are rotated per row pair."""
    assert tn in (128, 256, 512) and bm in (16, 32, 64, 128) and H % tn == 0 and (nbuf == 0 or bm >= 32)
    assert not rotate or (H // tn) & (H // tn - 1) == 0
    assert nwv == 4 and tn <= 256 or bm >= 64 and nbuf > 0 and tn >= 256
    ni, mr = tn // (16 * nwv), bm // 16
    tpr = tn // 8  # threads of an output row, 16 bytes each
    rpp = 64 * nwv // tpr  # rows per store pass
    pitch = bm * 128
    sc_bytes = (bm * (I // 32) + 1023) // 1024 * 1024  # the block's activation scale tile, staged in LDS
    row_b = tn * 2 + 16  # bytes per row of the bf16 output tile: the pad rotates the 16 rows of a store over the banks
    lds = max(nbuf * pitch + (sc_bytes if nbuf else 0), bm * row_b, 16)
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    st_kw = {"cache_modifier": SC1} if signal else {}
    assert w2r in (0, 1) and (not w2r or (tn in (256, 512) and nbw >= 2 and (nbuf == 0 or apipe)))
    # skip: the dead K rows of GEMM1's live mask (after the rows of ``A``) load out of range (module docstring)
    assert not skip or (w2r and nbuf == 0 and bm == 16 and signal and tn == 256)
    # the activation ring shares the weight ring's marks, so it needs the launch without ``A``'s own ring
    a_ring = bool(skip and nbuf == 0)
    assert not a_ring or (bm == 16 and nbw <= 5)  # nbw: A_STAGES' reach
    if w2r and nbuf:
        nbw = nbuf  # the weight stages share the activation ring's stages, marks and barriers
    w_off = nbuf * pitch + (sc_bytes if nbuf else 0)  # LDS offset of the weight ring (w2r)
    if w2r:
        cpr = tn // 32  # 16-byte chunks per K row of the tile (whole 128-byte lines from tn 256)
        rsh = max(1, 16 // cpr)  # rows per chunk-rotation step
        wv_bytes = 64 * tn  # one stage: 128 K rows x tn / 2 bytes
        n_wdma = 2 * cpr // nwv  # DMAs per wave and stage (64 lanes x 16 bytes each)
        rows_j = 64 * nwv // cpr  # K rows one DMA round covers
        assert ni % 2 == 0 and n_wdma * nwv * 1024 == wv_bytes and rows_j * cpr * 16 == 1024 * nwv
        a_off = w_off + nbw * wv_bytes  # LDS offset of the activation ring (a_ring): 16 rows x 256 K bytes a stage
        lds = max(lds, a_off + A_STAGES * 4096 if a_ring else a_off)

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb, ready, done):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // (H // tn), rb % (H // tn)
        nv_raw, e_raw = fx.Int32(NV[0]), fx.Int32(EIDS[mb])  # all four reads are in flight before the first is used
        if const_expr(hot):
            e_prev = fx.Int32(EIDS[(mb > 0).select(mb - 1, mb)])
            e_next = fx.Int32(EIDS[(mb + 1 < nmb).select(mb + 1, mb)])
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(nv_raw)))
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))
        if const_expr(rotate):
            nb = (nb + expert) & (H // tn - 1)

        def run(wcm):
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I // 2,
                                                   base_byte_offset=fx.Int64(expert) * (H * I // 2))
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=ne * H * (I // 32))
            if const_expr(sorted_out):
                out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=bm * H * 2,
                                                        base_byte_offset=fx.Int64(mb * bm) * (H * 2))
                ssq_r = buffer_ops.create_buffer_resource_from_addr(
                    _raw(done + fx.Int64(mb * bm) * ((H // tn) * 4)), num_records_bytes=bm * (H // tn) * 4)
            else:
                out = buffer_ops.create_buffer_resource(OUT, max_size=False,
                                                        num_records_bytes=m * (1 if rows_out else TOPK) * H * 2)
                if const_expr(row_ssq):
                    ssq_r = buffer_ops.create_buffer_resource_from_addr(
                        _raw(_tensor_addr(OUT) + fx.Int64(m) * (TOPK * H * 2)),
                        num_records_bytes=m * TOPK * (H // SSQ_COLS) * 4)
            ad = [((mb * mr + mi) * (KT2 * 2048) + lane * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(mb * mr + mi) * (KT2 * 16) + l16 for mi in range_constexpr(mr)]
            wd = [((nb * (tn // 16) + wave * ni + j) * KT2 * 1024 + q16 * 256 + l16 * 16) // 4
                  for j in range_constexpr(ni)]
            swd = [((expert * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * (KT2 // 2)) * 64 + q16 * 16 + l16
                   for j in range_constexpr(ni)]
            if const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, half d % 2; this wave issues d = wave + nwv j
                dma_src = [((mb * mr + (wave + nwv * j) // 2) * (KT2 * 2048) + ((wave + nwv * j) % 2) * 1024
                            + lane * 16) for j in range_constexpr(2 * mr // nwv)]

                def issue(t, with_w=True):
                    if const_expr(w2r and with_w):
                        issue_w(t)
                    for j in range_constexpr(2 * mr // nwv):
                        _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 2048)
                    if const_expr(t == 0):
                        for q in range_constexpr((sc_bytes // 1024 + nwv - 1) // nwv):
                            if const_expr((q + 1) * nwv <= sc_bytes // 1024):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                     mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                            else:
                                if wave < sc_bytes // 1024 - q * nwv:
                                    _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                         mb * bm * (I // 32) + (q * nwv + wave) * 1024)
                    fx.rocdl.asyncmark()

            if const_expr(w2r):
                sl, cb = (nb * tn) // W2R_SLICE, (nb * tn) % W2R_SLICE  # slice, first column of the tile in it
                wi = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(wave)))  # scalar: LDS bases (M0)
                # DMA round j of a stage: lane (wave, lane) fills LDS chunk (wave + nwv j) * 64 + lane, i.e. K row
                # r0 + rows_j j, chunk position lane % cpr, from global chunk (position ^ row rotation); rows_j j is a
                # multiple of rsh * cpr, so the rotation and the offset are per lane, the round a constant
                r0 = wi * (64 // cpr) + lane // cpr
                wsrc = (sl * (I * (W2R_SLICE // 2)) + r0 * (W2R_SLICE // 2) + cb // 2
                        + ((lane % cpr) ^ ((r0 // rsh) % cpr)) * 16)
                # transposing reads: lane group q16 reads K rows 32 q16 + l16 (+ 16 for the operand's second half);
                # the row layout swaps the 8-byte halves on rows with bit 5 set, i.e. odd q16
                rr = q16 * 32 + l16
                rot = (rr // rsh) % cpr
                hsw = (q16 & 1) * 8
                trd = [(rr * cpr + ((wi * (ni // 2) + b) ^ rot)) * 16 for b in range_constexpr(ni // 2)]
                tro = [hsw, 8 - hsw]  # byte offset of the 16-column half h of a chunk: (8 h) ^ hsw

                def stage_base(t):
                    return base + w_off + (t % nbw) * wv_bytes

                mv = [None]  # the block's 128 mask dwords, lane L holding dwords 2 L and 2 L + 1 (skip)

                def issue_w(t, masked=False):
                    st = stage_base(t)
                    for j in range_constexpr(n_wdma):
                        src = wsrc
                        if const_expr(masked):
                            # K row 32 j + r0 of step t: bit r0 of the step's dword j (rows_j == 32)
                            d = 4 * t + j
                            mword = fx.Int32(fx.rocdl.readlane(T.i32, _raw(fx.Int32(mv[0][d % 2])),
                                                               _raw(fx.Int32(d // 2))))
                            live = ((mword >> r0) & 1) != fx.Int32(0)
                            src = live.select(wsrc, fx.Int32(0x40000000))
                        _dma(wr, st + (wi + nwv * j) * 1024, src,
                             t * (128 * (W2R_SLICE // 2)) + j * rows_j * (W2R_SLICE // 2), aux=wcm)

                def issue_a(t):
                    # the four waves bring the activation codes of K steps t and t + 1, 1 KB each
                    if const_expr(t % 2 == 0):
                        _dma(ar, base + a_off + (t // 2 % A_STAGES) * 4096 + wave * 1024,
                             mb * (KT2 * 2048) + wave * 1024 + lane * 16, t * 2048)

                def lds_a(k):
                    st = base + a_off + (k // 2 % A_STAGES) * 4096 + (k % 2) * 2048
                    return _lds_load8(st, lane * 16, 1024 + lane * 16)

                def lds_w(k):
                    st = stage_base(k)
                    out = []
                    for j in range_constexpr(ni):
                        a = st + trd[j // 2] + tro[j % 2]
                        lo, hi = _lds_tr4(a), _lds_tr4(a + 256 * cpr)
                        out.append(Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int32))
                    return out

            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_s(k):
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return sbv[0]

            def load_w(k):
                bb = [buffer_ops.buffer_load(wr, wd[j], vec_width=4, dtype=fx.Int32, soffset_bytes=k * 1024,
                                             cache_modifier=wcm) for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256) for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_a(k):
                if const_expr(nbuf):
                    return None, None
                aa = None if const_expr(a_ring) else [_load8(ar, ad[mi], k * 2048, 1024) for mi in range_constexpr(mr)]
                sa = [_load_u8(sr, sd[mi] * 4 + q16, k * 64) for mi in range_constexpr(mr)]
                return aa, sa

            def lds_sa(k):
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((mi * KT2 + k) * 16 + l16) * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            acc = [[None] * ni for _ in range(mr)]
            epi_ids = [fx.Int32(IDS[mb * bm + rr * rpp + tx // tpr]) for rr in range_constexpr(bm // rpp)]
            if const_expr(signal):
                counter = ready + fx.Int64(mb) * READY_STRIDE
                got = _poll(counter)
            npre = 1 if skip else min(nbw - 1, KT2)  # weight stages issued before the wait (dense)
            if const_expr(w2r):
                # the first weight stages and scales are in flight before the wait (dense); with the activation ring
                # their marks are the activation stages' (stage t's group then also holds later weight stages: a
                # conservative wait)
                for t in range_constexpr(npre):
                    issue_w(t)
                    if const_expr(not nbuf):
                        fx.rocdl.asyncmark()
                sring = [load_s(k) for k in range_constexpr(pf)]
            else:
                wring = [load_w(k) for k in range_constexpr(pf)]
            if const_expr(signal):
                _await(counter, signal, got)
            if const_expr(skip):
                mskr = buffer_ops.create_buffer_resource_from_addr(
                    _raw(_tensor_addr(A) + fx.Int64(rows) * I + fx.Int64(mb) * ((I // 32) * 4)),
                    num_records_bytes=(I // 32) * 4)
                mv[0] = Vec(buffer_ops.buffer_load(mskr, lane * 2, vec_width=2, dtype=fx.Int32))
                if const_expr(a_ring):
                    for t in range_constexpr(npre):
                        issue_a(t)
                    fx.rocdl.asyncmark()
                for t in range_constexpr(npre, min(nbw - 1, KT2)):
                    issue_w(t, masked=True)
                    if const_expr(a_ring):
                        issue_a(t)
                    fx.rocdl.asyncmark()
            if const_expr(nbuf):
                for t in range_constexpr(nbuf - 1):
                    issue(t, with_w=False)
            aring = [load_a(k) for k in range_constexpr(pf)]

            def lds_frag(k, mi):
                st = base + (k % nbuf) * pitch
                return _lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)

            wnext, anext = [None], [None]
            if const_expr(apipe):
                fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                if const_expr(w2r):
                    wnext[0] = lds_w(0)
                issue(nbuf - 1)
            elif const_expr(w2r):
                fx.rocdl.wait_asyncmark(min(nbw - 2, KT2 - 1))
                fx.gpu.barrier()
                wnext[0] = lds_w(0)
                if const_expr(a_ring):
                    anext[0] = lds_a(0)
                if const_expr(nbw - 1 < KT2):
                    issue_w(nbw - 1, masked=skip)
                    if const_expr(a_ring):
                        issue_a(nbw - 1)
                    fx.rocdl.asyncmark()
            for k in range_constexpr(KT2):
                if const_expr(nbuf and not apipe):
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1 - k))
                    fx.gpu.barrier()
                if const_expr(k + pf < KT2):
                    if const_expr(w2r):
                        sring.append(load_s(k + pf))
                    else:
                        wring.append(load_w(k + pf))
                    aring.append(load_a(k + pf))
                if const_expr(w2r):
                    bb, sb, acur = wnext[0], sring.pop(0), anext[0]
                    if const_expr(not apipe and k + 1 < KT2):
                        # step k + 1's stage has landed in every wave, and every wave has read step k's slot (its
                        # fragments are in registers) before the slot is refilled with step k + nbw
                        fx.rocdl.wait_asyncmark(min(nbw - 2, KT2 - 2 - k))
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
                        wnext[0] = lds_w(k + 1)
                        if const_expr(a_ring):
                            anext[0] = lds_a(k + 1)
                        if const_expr(k + nbw < KT2):
                            issue_w(k + nbw, masked=skip)
                            if const_expr(a_ring):
                                issue_a(k + nbw)
                            fx.rocdl.asyncmark()
                else:
                    bb, sb = wring.pop(0)
                aa, sa = aring.pop(0)
                if const_expr(a_ring):
                    aa = [acur]
                if const_expr(nbuf):
                    sa = lds_sa(k)
                if const_expr(apipe):
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < KT2):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(w2r):
                                wnext[0] = lds_w(k + 1)  # bb keeps step k's fragments for the last row tile
                            if const_expr(k + nbuf < KT2):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                               w_first=True)
                else:
                    if const_expr(nbuf):
                        aa = [lds_frag(k, mi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < KT2):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi],
                                               (k % 2) * 2 + j % 2, w_first=True)
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            fx.gpu.barrier()
            for mi in range_constexpr(mr):
                for j in range_constexpr(ni):
                    v = Vec(flat[mi * ni + j])
                    lo = Vec.from_elements([v[0], v[1]], fx.Float32).to(fx.BFloat16)
                    hi = Vec.from_elements([v[2], v[3]], fx.Float32).to(fx.BFloat16)
                    col = wave * (16 * ni) + j * 16 + q16 * 4
                    llvm.StoreOp(_raw(Vec.from_elements([lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]], fx.Int32)),
                                 _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2), alignment=8)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                packed = epi_ids[rr]
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                dst = row if sorted_out else (token if rows_out else token * TOPK + slot)
                col = tx % tpr * 8
                v = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16))
                buffer_ops.buffer_store(v, out, (dst * H + nb * tn + col) // 2, mask=token < m, **st_kw)
                if const_expr(sorted_out or row_ssq):
                    sq = fx.Float32(0.0)
                    for j in range_constexpr(4):
                        dw = fx.Int32(v[j])
                        lo, hi = (dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)
                        sq = fx.math.fma(hi, hi, fx.math.fma(lo, lo, sq))
                    red = tpr if sorted_out else min(tpr, SSQ_COLS // 8)  # lanes per square sum
                    for sh in range_constexpr(red.bit_length() - 1):
                        sq = sq + sq.shuffle_xor(1 << sh, 64)
                    if const_expr(sorted_out):
                        buffer_ops.buffer_store(sq, ssq_r, row * (H // tn) + nb, mask=(token < m) & (tx % tpr == 0))
                    else:
                        buffer_ops.buffer_store(sq, ssq_r, dst * (H // SSQ_COLS) + nb * (tn // SSQ_COLS)
                                                + tx % tpr // red, mask=(token < m) & (tx % red == 0), **st_kw)
            if const_expr(signal):
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                if const_expr(combine):
                    _retire_block(counter, H // tn, done)
                else:
                    _retire(counter, H // tn)

        if mb * bm < nr:
            # an expert with several blocks reads its weights once per block: cached loads let concurrent blocks
            # share them in L2, a lone block streams them non-temporally
            if const_expr(hot):
                has_prev = (mb > 0) & (e_prev == e_raw)
                has_next = ((mb + 1) * bm < nr) & (e_next == e_raw)
                if has_prev | has_next:
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, lds


@functools.cache
def _combine_split_tile(*, ne=E):
    """The combine body (``_combine_tile``'s arguments, ``wid`` in place of ``tok0``) of workgroup ``wid``: token
    ``wid // COMBINE_SPLIT``, columns ``[wid % COMBINE_SPLIT * 2048, + 2048)``. A slot's rstd sums the 64 square sums
    GEMM2 stored for its row (``tn2`` 128); the rest is ``_combine_tile``'s math, in its order."""
    cols = 8
    assert H // COMBINE_SPLIT == THREADS * cols
    npart = H // SSQ_COLS

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    @flyc.jit
    def tile(base, wid, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off):
        tx = fx.thread_idx.x
        token = wid // COMBINE_SPLIT
        if token < m:
            got = _poll(done)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * H * 2)
            qr = buffer_ops.create_buffer_resource_from_addr(_raw(_tensor_addr(SLOTS) + fx.Int64(m) * (TOPK * H * 2)),
                                                             num_records_bytes=m * TOPK * npart * 4)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
            routed, experts, weights = [], [], []
            for s in range_constexpr(TOPK):
                e_s = fx.Int32(TID[token * TOPK + s]) - e_off
                ok_s = (e_s >= 0) & (e_s < ne)
                routed.append(ok_s)
                experts.append(ok_s.select(e_s, fx.Int32(0)))
                weights.append(fx.Float32(TW[token * TOPK + s]))
            ps, pj = tx // 32, tx % 32  # 32 lanes per slot, two square sums each
            e_q = fx.Int32(TID[token * TOPK + ps]) - e_off
            ok_q = (e_q >= 0) & (e_q < ne)
            _await(done, need, got, 20)
            q0 = (token * TOPK + ps) * npart + pj
            tot = (fx.Float32(buffer_ops.buffer_load(qr, q0, vec_width=1, dtype=fx.Float32, mask=ok_q))
                   + fx.Float32(buffer_ops.buffer_load(qr, q0 + npart // 2, vec_width=1, dtype=fx.Float32, mask=ok_q)))
            for sh in range_constexpr(5):
                tot = tot + tot.shuffle_xor(1 << sh, 64)
            if pj == 0:
                llvm.StoreOp(_raw(tot), _lds_ptr(base, ps * 4), alignment=4)
            fx.gpu.barrier()
            rstd = []
            for s in range_constexpr(TOPK):
                t_s = fx.Float32(llvm.load(T.f32, _lds_ptr(base, s * 4), alignment=4))
                r_val = fx.Float32(fx.rocdl.rsq(T.f32, _raw(t_s / fx.Float32(float(H)) + eps)))
                rstd.append(routed[s].select(r_val, fx.Float32(0.0)))
            c = wid % COMBINE_SPLIT * THREADS + tx
            acc = [None] * cols
            for s in range_constexpr(TOPK):
                v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                      vec_width=4, dtype=fx.Int32, mask=routed[s])))
                sc_off = (experts[s] * H + c * cols)
                sc = [Vec(buffer_ops.buffer_load(scr, sc_off + h * 4, vec_width=4, dtype=fx.Float32,
                                                 mask=routed[s])) for h in range_constexpr(2)]
                y = [v[j] * rstd[s] * fx.Float32(sc[j // 4][j % 4]) for j in range_constexpr(cols)]
                nb = unpack([Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                             .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)])
                for j in range_constexpr(cols):
                    t = nb[j] * weights[s]
                    acc[j] = t if s == 0 else acc[j] + t
            packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                      .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2)
            _retire(done, n_wg)

    return tile, TOPK * 4


@functools.cache
def _combine_tile(*, signal=False, threads=THREADS, step=1, per_wg=1, ne=E):
    """The combine body ``tile(base, tok0, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off)`` of the
    workgroup that
    owns tokens ``tok0``, ``tok0 + step``, ... (``per_wg`` of them; ``base``: ``threads // 64 * 8`` floats of LDS):
    bf16 slots ``[m, 8, 8192]`` -> ``[m, 8192]``. Slot ``s`` of local expert ``e = TID[t, s]`` becomes
    ``bf16(y * rstd * SCALE[e])`` with ``rstd = rsq(mean(y^2) + eps)`` over its row (a fixed reduction tree),
    weighted by ``TW[t, s]`` and summed in slot order in FP32 with one rounding; a slot whose id is outside [0, ne)
    counts as zero.
    ``signal``: waits until ``need`` GEMM2 tiles have counted at ``done``; the last of the ``n_wg`` workgroups resets the
    counters."""
    cols = 8  # bf16 per thread and step
    chunks = H // cols
    assert chunks % threads == 0
    passes = chunks // threads
    waves = threads // 64

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    @flyc.jit
    def tile(base, tok0, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        if tok0 < m:
            if const_expr(signal):
                got = _poll(done)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * H * 2)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
            tokens = [tok0 + i * step for i in range_constexpr(per_wg)]
            routed, experts, weights = [], [], []
            for token in tokens:
                ok_t = token < m
                tc = ok_t.select(token, tok0)
                row, er, wr = [], [], []
                for s in range_constexpr(TOPK):
                    e_s = fx.Int32(TID[tc * TOPK + s]) - e_off
                    ok_s = (e_s >= 0) & (e_s < ne) & ok_t
                    row.append(ok_s)
                    er.append(ok_s.select(e_s, fx.Int32(0)))
                    wr.append(fx.Float32(TW[tc * TOPK + s]))
                routed.append(row)
                experts.append(er)
                weights.append(wr)
            if const_expr(signal):
                _await(done, need, got, 20)
            for i in range_constexpr(per_wg):
                token = tokens[i]
                ssq = [fx.Float32(0.0) for _ in range_constexpr(TOPK)]
                for p in range_constexpr(passes):
                    c = tx + p * threads
                    for s in range_constexpr(TOPK):
                        v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                              vec_width=4, dtype=fx.Int32, mask=routed[i][s])))
                        for x in v:
                            ssq[s] = fx.math.fma(x, x, ssq[s])
                for s in range_constexpr(TOPK):
                    for sh in range_constexpr(6):
                        ssq[s] = ssq[s] + ssq[s].shuffle_xor(1 << sh, 64)
                if lane == 0:
                    for s in range_constexpr(TOPK):
                        llvm.StoreOp(_raw(ssq[s]), _lds_ptr(base, (wave * TOPK + s) * 4), alignment=4)
                fx.gpu.barrier()
                rstd = []
                for s in range_constexpr(TOPK):
                    tot = fx.Float32(llvm.load(T.f32, _lds_ptr(base, s * 4), alignment=4))
                    for w in range_constexpr(1, waves):
                        tot = tot + fx.Float32(llvm.load(T.f32, _lds_ptr(base, (w * TOPK + s) * 4), alignment=4))
                    r_val = fx.Float32(fx.rocdl.rsq(T.f32, _raw(tot / fx.Float32(float(H)) + eps)))
                    rstd.append(routed[i][s].select(r_val, fx.Float32(0.0)))
                fx.gpu.barrier()  # every wave read the partials before the next token overwrites them
                for p in range_constexpr(passes):
                    c = tx + p * threads
                    acc = [None] * cols
                    for s in range_constexpr(TOPK):
                        v = unpack(Vec(buffer_ops.buffer_load(sr, ((token * TOPK + s) * H + c * cols) // 2,
                                                              vec_width=4, dtype=fx.Int32, mask=routed[i][s])))
                        sc_off = (experts[i][s] * H + c * cols)
                        sc = [Vec(buffer_ops.buffer_load(scr, sc_off + h * 4, vec_width=4, dtype=fx.Float32,
                                                         mask=routed[i][s])) for h in range_constexpr(2)]
                        y = [v[j] * rstd[s] * fx.Float32(sc[j // 4][j % 4]) for j in range_constexpr(cols)]
                        nb = unpack([Vec.from_elements([y[2 * j], y[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                                     .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)])
                        for j in range_constexpr(cols):
                            t = nb[j] * weights[i][s]
                            acc[j] = t if s == 0 else acc[j] + t
                    packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                              .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
                    buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2,
                                            mask=token < m)
            if const_expr(signal):
                _retire(done, n_wg)

    return tile, waves * TOPK * 4


@functools.cache
def _combine_routed_tile(*, ne=E):
    """``_combine_tile`` for one token a workgroup, 256 threads and ``signal``, over the token's routed slots only: the
    same bits. The routed slots are packed in slot order. The rows of the first ``COMBINE_HELD`` stay in registers from
    the square sums to the normalize pass, a slot the token does not have is branched over, and the first two passes of
    their scale rows are loaded before the wait. Later slots (rare on the ring placement) take their square sums first
    and are read again in each normalize pass."""
    cols, threads, held = 8, THREADS, COMBINE_HELD
    passes, waves = H // cols // threads, threads // 64
    none = 0x1FFF0000  # dword offset of a slot the token does not have: past every buffer here, its loads give 0

    def unpack(raw):
        out = []
        for j in range_constexpr(cols // 2):
            dw = fx.Int32(raw[j])
            out += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        return out

    def pin(row):
        """The held row behind a register-to-register tie: without it the normalize pass reuses the square sums'
        unpacked values, twice the registers."""
        return Vec(llvm.inline_asm(T.vec(4, T.i32), [_raw(row)], "", "=v,0", has_side_effects=True))

    @flyc.jit
    def tile(base, tok0, TID, TW, SCALE, SLOTS, OUT, m, eps, done, need, n_wg, e_off):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        if tok0 < m:
            got = _poll(done)
            sr = buffer_ops.create_buffer_resource(SLOTS, max_size=False, num_records_bytes=m * TOPK * H * 2)
            outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
            scr = buffer_ops.create_buffer_resource(SCALE, max_size=False, num_records_bytes=ne * H * 4)
            # the routed slots packed in slot order (uniform): 4 bits of slot and 8 of expert each, and their count
            slot_f, exp_f, nr = fx.Int32(0), fx.Int64(0), fx.Int32(0)
            sgn = fx.Int32(-(1 << 31))  # an unrouted slot adds 0 * weight: +0 unless every such weight is negative
            for s in range_constexpr(TOPK):
                e_s = fx.Int32(TID[tok0 * TOPK + s]) - e_off
                on = ((e_s >= 0) & (e_s < ne)).select(fx.Int32(-1), fx.Int32(0))
                slot_f = slot_f | ((on & s) << (nr * 4))
                exp_f = exp_f | (fx.Int64(fx.Uint32(on & e_s)) << fx.Int64(nr * 8))
                sgn = sgn & (on | fx.Float32(TW[tok0 * TOPK + s]).bitcast(fx.Int32))
                nr = nr - on
            zero = sgn.bitcast(fx.Float32)
            wt_j = [fx.Float32(TW[tok0 * TOPK + ((slot_f >> (j * 4)) & 15)]) for j in range_constexpr(TOPK)]

            def row_of(j):
                return (nr > j).select((tok0 * TOPK + ((slot_f >> (j * 4)) & 15)) * (H // 2), fx.Int32(none))

            def scale_of(j):
                return (nr > j).select((fx.Int32(exp_f >> fx.Int64(j * 8)) & 255) * H, fx.Int32(none))

            def load_row(j, p):
                return Vec(buffer_ops.buffer_load(sr, row_of(j) + (tx + p * threads) * (cols // 2), vec_width=4,
                                                  dtype=fx.Int32))

            def load_scale(j, p):
                return [Vec(buffer_ops.buffer_load(scr, scale_of(j) + (tx + p * threads) * cols + h * 4, vec_width=4,
                                                   dtype=fx.Float32)) for h in range_constexpr(2)]

            def square_sum(rows):
                q = fx.Float32(0.0)
                for p in range_constexpr(passes):
                    for x in unpack(rows[p]):
                        q = fx.math.fma(x, x, q)
                for sh in range_constexpr(6):
                    q = q + q.shuffle_xor(1 << sh, 64)
                return q

            def put(j, q):
                if lane == 0:
                    llvm.StoreOp(_raw(q), _lds_ptr(base, (wave * TOPK + j) * 4), alignment=4)

            def add_slot(acc, row, r, sc, weight):
                v = unpack(row)
                y = [v[i] * r * fx.Float32(sc[i // 4][i % 4]) for i in range_constexpr(cols)]
                nb = unpack([Vec.from_elements([y[2 * i], y[2 * i + 1]], fx.Float32).to(fx.BFloat16)
                             .bitcast(fx.Int32)[0] for i in range_constexpr(cols // 2)])
                return [acc[i] + nb[i] * weight for i in range_constexpr(cols)]

            sc = [[load_scale(j, p) for j in range_constexpr(held)] for p in range_constexpr(2)]
            _await(done, need, got, 20)
            if nr > held:
                far = [[load_row(j, p) for p in range_constexpr(passes)] for j in range_constexpr(held, TOPK)]
                for j in range_constexpr(held, TOPK):
                    put(j, square_sum(far[j - held]))
            raw = [[load_row(j, p) for p in range_constexpr(passes)] for j in range_constexpr(held)]
            for j in range_constexpr(held):
                if nr > j:
                    put(j, square_sum(raw[j]))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            rstd = []
            for j in range_constexpr(TOPK):
                tot = fx.Float32(llvm.load(T.f32, _lds_ptr(base, j * 4), alignment=4))
                for w in range_constexpr(1, waves):
                    tot = tot + fx.Float32(llvm.load(T.f32, _lds_ptr(base, (w * TOPK + j) * 4), alignment=4))
                rstd.append(fx.Float32(fx.rocdl.rsq(T.f32, _raw(tot / fx.Float32(float(H)) + eps))))
            for p in range_constexpr(passes):
                acc = [zero for _ in range_constexpr(cols)]
                nxt = []
                for j in range_constexpr(held):
                    if nr > j:
                        acc = add_slot(acc, pin(raw[j][p]), rstd[j], sc[p][j], wt_j[j])
                    if const_expr(p + 2 < passes):  # into the registers this slot's scales leave
                        nxt.append(load_scale(j, p + 2))
                sc.append(nxt)
                if nr > held:
                    fr = [load_row(j, p) for j in range_constexpr(held, TOPK)]
                    fs = [load_scale(j, p) for j in range_constexpr(held, TOPK)]
                    for j in range_constexpr(held, TOPK):
                        if nr > j:
                            acc = add_slot(acc, fr[j - held], rstd[j], fs[j - held], wt_j[j])
                packed = [Vec.from_elements([acc[2 * i], acc[2 * i + 1]], fx.Float32).to(fx.BFloat16)
                          .bitcast(fx.Int32)[0] for i in range_constexpr(cols // 2)]
                buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr,
                                        (tok0 * H + (tx + p * threads) * cols) // 2)
            _retire(done, n_wg)

    return tile, waves * TOPK * 4


@functools.cache
@launcher
def compile_gemm1(*, kw=4, pf=3, bm=16, ni=2, nbuf=0, nwv=4, ne=E, hot=False, ks=1, wpe=0, afull=False):
    tile, tn, lds = _gemm1_tile(kw=kw, pf=pf, bm=bm, ni=ni, nbuf=nbuf, nwv=nwv, ne=ne, hot=hot, ks=ks, afull=afull)
    threads = 64 * nwv
    name = (f"moe_gemm1_a8w4_relu2_mxfp8_h8192_i4096_bm{bm}_tn{tn}_kw{kw}_pf{pf}"
            + (f"_ring{nbuf}" if nbuf else "") + (f"_ks{ks}" if ks != 1 else "") + (f"_w{nwv}" if nwv != 4 else "")
            + ("_hot" if hot else "") + (f"_wpe{wpe}" if wpe else "") + ("_afull" if afull else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), A, AS, W, WS, Q, S, IDS, EIDS, NV, m,
             rows, nmb, fx.Int64(0))

    @flyc.jit
    def launch_gemm1(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
                     IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32,
                     stream: fx.Stream):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows, nmb).launch(
            grid=(nmb * (I // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_gemm1.kernel_name = name
    if wpe:
        launch_gemm1.compile_hints = {"waves_per_eu": wpe}
    return launch_gemm1


@functools.cache
@launcher
def compile_gemm2(*, tn=256, bm=16, pf=3, nbuf=0, hot=False, nwv=4, ne=E):
    tile, lds = _gemm2_tile(tn=tn, bm=bm, pf=pf, nbuf=nbuf, hot=hot, nwv=nwv, ne=ne)
    threads = 64 * nwv
    name = (f"moe_gemm2_a8w4_slots_h8192_i4096_bm{bm}_tn{tn}_pf{pf}" + (f"_ring{nbuf}" if nbuf else "")
            + ("_hot" if hot else "") + (f"_w{nwv}" if nwv != 4 else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor, IDS: fx.Tensor,
               WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m,
             rows, nmb, fx.Int64(0), fx.Int64(0))

    @flyc.jit
    def launch_gemm2(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor, IDS: fx.Tensor,
                     WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32,
                     stream: fx.Stream):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows, nmb).launch(
            grid=(nmb * (H // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_gemm2.kernel_name = name
    return launch_gemm2


@functools.cache
@launcher
def compile_combine(*, ne=E, threads=THREADS):
    """The combine alone; ``threads`` sets its reduction tree, so it matches the fused launch with as many waves."""
    tile, lds = _combine_tile(threads=threads, ne=ne)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=f"moe_combine_rmsnorm_slots_h8192_top8_t{threads}", known_block_size=[threads, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, SCALE: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, m: fx.Int32,
               eps_bits: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), TID, TW, SCALE, SLOTS, OUT, m,
             eps_bits.bitcast(fx.Float32), fx.Int64(0), fx.Int32(0), fx.Int32(0), fx.Int32(0))

    @flyc.jit
    def launch_combine(TID: fx.Tensor, TW: fx.Tensor, SCALE: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor,
                       m: fx.Int32, eps_bits: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, SCALE, SLOTS, OUT, m, eps_bits).launch(grid=(m, 1, 1), block=(threads, 1, 1), stream=stream)
    return launch_combine


@functools.cache
@launcher
def compile_experts(*, bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot=False, nwv=4, cw=1, rows_out=False, ne=E,
                    hot1=False, split=False, w2r=0, nbw=3, skip=False, routed=False):
    """GEMM1, GEMM2 and the combine in one launch (module docstring); ``rows_out``: no combine, ``OUT`` holds the
    unweighted rows in input row order; ``split``: ``COMBINE_SPLIT`` combine workgroups per token (at most
    ``COMBINE_WGS // COMBINE_SPLIT`` tokens; ``SLOTS`` holds the square sums after the slot rows)."""
    threads = 64 * nwv
    g1, tn1, lds1 = _gemm1_tile(kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=nb1, signal=True, nwv=nwv, ne=ne, hot=hot1,
                                mask_out=skip)
    n_ready = I // tn1
    g2, lds2 = _gemm2_tile(tn=tn2, bm=bm, pf=pf2, nbuf=nb2, signal=n_ready, rows_out=rows_out, combine=not rows_out,
                           hot=hot, nwv=nwv, ne=ne, row_ssq=split, w2r=w2r, nbw=nbw, skip=skip)
    if split:
        assert cw == 1 and threads == THREADS and tn2 % SSQ_COLS == 0 and not rows_out
        cm, ldsc = _combine_split_tile(ne=ne)
    elif routed:
        assert cw == 1 and threads == THREADS and not rows_out
        cm, ldsc = _combine_routed_tile(ne=ne)
    else:
        cm, ldsc = _combine_tile(signal=True, threads=threads, step=COMBINE_WGS, per_wg=cw, ne=ne)
    lds = max(lds1, lds2, ldsc)
    c1, c2 = I // tn1, H // tn2
    name = (f"moe_experts_a8w4_relu2_norm_h8192_i4096_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_r{nb1}_g2_tn{tn2}_pf{pf2}_r{nb2}"
            + ("_hot" if hot else "") + ("_hot1" if hot1 else "") + (f"_w{nwv}" if nwv != 4 else "")
            + (f"_c{cw}" if cw != 1 else "")
            + ("_rows" if rows_out else "") + ("_split" if split else "")
            + (f"_w2r{w2r}s{nbw}" if w2r else "") + ("_skip" if skip else "") + ("_routed" if routed else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               W2: fx.Tensor, WS2: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor,
               SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, READY: fx.Tensor,
               m: fx.Int32, rows: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32, e_off: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        ready = _tensor_addr(READY)
        done = ready + fx.Int64(nmb) * READY_STRIDE
        live = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0])))) // bm
        n1 = live * c1
        n2 = live * c2
        if bid < n1:
            g1(base, bid, A, AS, W13, WS13, Q, S, IDS, EIDS, NV, m, rows, nmb, ready)
        else:
            if bid < n1 + n2:
                g2(base, bid - n1, Q, S, W2, WS2, OUT if rows_out else SLOTS, IDS, WT, EIDS, NV, m, rows, nmb, ready,
                   done)
            else:
                if const_expr(not rows_out) & (bid >= nmb * (c1 + c2)):
                    cm(base, bid - nmb * (c1 + c2), TID, TW, SCALE, SLOTS, OUT, m, eps_bits.bitcast(fx.Float32), done,
                       fx.Int32(NV[0]) // bm,
                       m * COMBINE_SPLIT if const_expr(split) else (m < COMBINE_WGS).select(m, fx.Int32(COMBINE_WGS)),
                       e_off)

    @flyc.jit
    def launch_experts(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
                       W2: fx.Tensor, WS2: fx.Tensor, SLOTS: fx.Tensor, OUT: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor,
                       SCALE: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
                       READY: fx.Tensor, m: fx.Int32, rows: fx.Int32, nmb: fx.Int32, eps_bits: fx.Int32,
                       e_off: fx.Int32, stream: fx.Stream):
        kernel(A, AS, W13, WS13, Q, S, W2, WS2, SLOTS, OUT, TID, TW, SCALE, IDS, WT, EIDS, NV, READY, m, rows, nmb,
               eps_bits, e_off).launch(
            grid=(nmb * (c1 + c2) + (0 if rows_out else COMBINE_WGS), 1, 1), block=(threads, 1, 1), stream=stream)
    launch_experts.kernel_name = name
    return launch_experts


@flyc.jit
def _quant_tile(row, X, XQ, XS, m):
    """bf16 row ``row`` of ``X`` ``[m, 8192]`` -> e4m3 codes and row-major e8m0 per 32 columns (``_e8m0``: the rule
    of ``reference.quantize_mxfp8``); a thread owns 8 columns, four threads one scale group."""
    tx = fx.thread_idx.x
    xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * H * 2)
    qr = buffer_ops.create_buffer_resource(XQ, max_size=False, num_records_bytes=m * H)
    sr = buffer_ops.create_buffer_resource(XS, max_size=False, num_records_bytes=m * (H // 32))
    chunks = H // 8
    for p in range_constexpr((chunks + THREADS - 1) // THREADS):
        c = tx + p * THREADS
        ok = c < chunks
        raw = Vec(buffer_ops.buffer_load(xr, (row * H + c * 8) // 2, vec_width=4, dtype=fx.Int32, mask=ok))
        v = []
        for j in range_constexpr(4):
            dw = fx.Int32(raw[j])
            v += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        amax = fx.math.absf(v[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(v[j])
            amax = (amax > z).select(amax, z)
        for sh in range_constexpr(2):
            z = amax.shuffle_xor(1 << sh, 64)
            amax = (amax > z).select(amax, z)
        e = _e8m0(amax)
        scale = (e << 23).bitcast(fx.Float32)
        lo = _fp8(_fp8(fx.Int32(0), v[0], v[1], scale, False), v[2], v[3], scale, True)
        hi = _fp8(_fp8(fx.Int32(0), v[4], v[5], scale, False), v[6], v[7], scale, True)
        buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), qr, (row * H + c * 8) // 4, mask=ok)
        buffer_ops.buffer_store(e.to(fx.Int8), sr, row * (H // 32) + c // 4, offset_is_bytes=True,
                                mask=ok & (tx % 4 == 0))


# The ring placement (``compile_sort(ring=True)``): rank r holds block r of the RING_E experts and copies of some of
# block r - 1's experts in local slots RING_BLOCK.. . Its int32 table: the half in force (T_PHASE); per half and layer
# each block's copied experts as a mask (T_MASK) and the copy slot of each expert of block r - 1 (T_SLOT, -1: none);
# per layer the counts of picked experts the rank ran (T_COUNT; the host sums them over the ranks). The serving host
# owns the copies and both halves.
RING_E, RING_NB = 256, 8
RING_BLOCK = RING_E // RING_NB
RING_LAYERS = 64
T_PHASE, T_MASK = 64, 128
T_SLOT = T_MASK + 2 * RING_LAYERS * RING_NB
T_COUNT = T_SLOT + 2 * RING_LAYERS * RING_BLOCK
T_WORDS = T_COUNT + RING_LAYERS * RING_E
# ceil(2^16 / d): floor(x M_d / 2^16) = floor(x / d) for x < 2^13
_RCP16 = {d: -(-(1 << 16) // d) for d in range(2, RING_NB + 1)}


def _ctpop64(v):
    return fx.Int32(fx.Int64(llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [fx.Int64(v).ir_value()], [], [])))


def _bpermute(src_lane, v):
    return fx.Int32(fx.rocdl.ds_bpermute(T.i32, fx.Int32(src_lane) * 4, fx.Int32(v)))


def _ballot(pred):
    return fx.Int64(fx.rocdl.ballot(T.i64, fx.as_ir_value(pred)))


@flyc.jit
def _ring_plan(smem, RING, tids, n_pairs, e_off, layer, tx, wave):
    """``smem.emap[e]``: the local slot that runs global expert e on this rank, -1 where another rank does. Of block
    b's picked experts with a copy, the ``moved[b]`` highest-indexed run on rank b + 1, the rest of its picks on rank
    b; ``moved`` is the smallest flow on the ring whose busiest rank reaches the min-max bound: the smallest T from
    Tm (the largest of ceil(arc / min(n + 1, ranks)) over every arc of n consecutive blocks) whose minimal flow (the
    largest arc excess over n T, at least 0) fits each block's copied picks; none within 8: nothing moves. Adds the
    picked experts this rank runs to ``layer``'s counts (summed over the ranks: the step's picks)."""
    nb, blk_e = RING_NB, RING_BLOCK
    flag, pv = smem.flag.ptr, smem.pv.ptr
    # both halves' words, issued ahead of the barriers; the half in force picks after
    lane = tx % 64
    blk = lane % nb
    i = tx % blk_e
    mw = [fx.Int32(RING[T_MASK + (q * RING_LAYERS + layer) * nb + blk]) for q in range_constexpr(2)]
    sw = [fx.Int32(RING[T_SLOT + (q * RING_LAYERS + layer) * blk_e + i]) for q in range_constexpr(2)]
    half = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(RING[T_PHASE]))))
    flag[tx] = 0
    fx.gpu.barrier()
    for k, e in enumerate(tids):
        if (tx + k * THREADS < n_pairs) & (e >= 0) & (e < RING_E):  # padding rows carry -1
            flag[e] = 1
    fx.gpu.barrier()
    rank = e_off // blk_e
    prev = (rank + (nb - 1)) % nb
    h1 = half == 1
    if wave == 0:
        words = [_ballot(fx.Int32(flag[lane + 64 * j]) != 0) for j in range_constexpr(RING_E // 64)]

        def block_mask(b):
            w = words[0]
            for j in range_constexpr(1, RING_E // 64):
                w = ((b // 2) == j).select(words[j], w)
            return (w >> fx.Int64((b % 2) * blk_e)) & fx.Int64((1 << blk_e) - 1)

        hw = h1.select(mw[1], mw[0])
        hmask = fx.Int64(fx.Uint32(hw))
        bm = block_mask(blk)
        cap = _ctpop64(bm & hmask)
        pinc = _wave_incl_scan((lane < 2 * nb).select(_ctpop64(bm), fx.Int32(0)))
        n = lane // nb + 1
        arc = _bpermute(blk + nb, pinc) - _bpermute(blk + nb - n, pinc)
        rcp = fx.Int32(_RCP16[nb])
        for d in range_constexpr(2, nb):
            rcp = (n + 1 == d).select(fx.Int32(_RCP16[d]), rcp)
        reach = fx.min(n + 1, fx.Int32(nb))
        tm = ((arc + reach - 1) * rcp) >> 16
        for off in range_constexpr(6):
            tm = fx.max(tm, _bpermute(lane ^ (1 << off), tm))
        moved = fx.Int32(0)
        for t in range_constexpr(7, -1, -1):
            v = arc - n * (tm + t)
            for off in range_constexpr(3, 6):
                v = fx.max(v, _bpermute(lane ^ (1 << off), v))
            v = fx.max(v, fx.Int32(0))
            ok = _ballot(v > cap) == fx.Int64(0)
            moved = ok.select(v, moved)
        own_m, prev_m = block_mask(rank), block_mask(prev)
        own_h = fx.Int64(fx.Uint32(fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(hw), fx.as_ir_value(rank)))))
        prev_h = fx.Int64(fx.Uint32(fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(hw), fx.as_ir_value(prev)))))
        own_mv = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(moved), fx.as_ir_value(rank)))
        prev_mv = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(moved), fx.as_ir_value(prev)))
        if lane == 0:
            pv[0] = fx.Int32(own_m & own_h)
            pv[1] = fx.Int32(prev_m & prev_h)
            pv[2] = own_mv
            pv[3] = prev_mv
    fx.gpu.barrier()
    # one thread an expert (THREADS == RING_E)
    b = tx // blk_e
    own_hm, prev_hm = fx.Int64(fx.Uint32(fx.Int32(pv[0]))), fx.Int64(fx.Uint32(fx.Int32(pv[1])))
    above = fx.Int64(i + 1)
    mv_own = (((own_hm >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)) & (_ctpop64(own_hm >> above) < fx.Int32(pv[2]))
    mv_prev = (((prev_hm >> fx.Int64(i)) & fx.Int64(1)) != fx.Int64(0)) & (
        _ctpop64(prev_hm >> above) < fx.Int32(pv[3]))
    slot = h1.select(sw[1], sw[0])
    m1 = (b == prev).select(mv_prev.select(blk_e + slot, fx.Int32(-1)), fx.Int32(-1))
    mine = (b == rank).select(mv_own.select(fx.Int32(-1), i), m1)
    smem.emap.ptr[tx] = mine
    if (fx.Int32(flag[tx]) != 0) & (mine >= 0):
        _atomic_agent(llvm.AtomicBinOp.add, _tensor_addr(RING) + fx.Int64(T_COUNT + layer * RING_E + tx) * 4, 1)
    fx.gpu.barrier()


@flyc.jit
def _ring_plan_cost(smem, RING, tids, n_pairs, e_off, layer, tx, wave):
    """``_ring_plan`` with the experts weighted by their cost: a picked expert with n picks weighs
    ``16 + 10 (ceil(n / 16) - 1) + n // 2``, integers, so that every rank derives the same plan. ``flow[b]``, what
    block b hands to rank b + 1, is ``_ring_plan``'s minimal flow of the block weights at the bound T itself (no search
    over T); each block then moves the subset of its copied picked experts (at most 8, in index order) whose weight is
    nearest to ``flow[b]`` (ties: the smallest subset code). ``smem.ids`` is scratch here: words [0, 256) the weights,
    [256, 264) the block weights."""
    nb, blk_e = RING_NB, RING_BLOCK
    cnt, pv, sc = smem.flag.ptr, smem.pv.ptr, smem.ids.ptr
    lane = tx % 64
    blk = lane % nb
    i = tx % blk_e
    mw = [fx.Int32(RING[T_MASK + (q * RING_LAYERS + layer) * nb + blk]) for q in range_constexpr(2)]
    sw = [fx.Int32(RING[T_SLOT + (q * RING_LAYERS + layer) * blk_e + i]) for q in range_constexpr(2)]
    half = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(RING[T_PHASE]))))
    cnt[tx] = 0
    fx.gpu.barrier()
    for k, e in enumerate(tids):
        if (tx + k * THREADS < n_pairs) & (e >= 0) & (e < RING_E):  # padding rows carry -1
            _lds_atomic_add_i32(cnt + e, 1)
    fx.gpu.barrier()
    rank = e_off // blk_e
    prev = (rank + (nb - 1)) % nb
    h1 = half == 1
    n_e = fx.Int32(cnt[tx])
    w_e = (n_e > 0).select(6 + 10 * ((n_e + 15) >> 4) + (n_e >> 1), fx.Int32(0))
    sc[tx] = w_e
    tot = w_e
    for sh in range_constexpr(5):
        tot = tot + tot.shuffle_xor(1 << sh, 64)
    if i == 0:
        sc[RING_E + tx // blk_e] = tot
    fx.gpu.barrier()
    if wave == 0:
        pinc = _wave_incl_scan((lane < 2 * nb).select(fx.Int32(sc[RING_E + blk]), fx.Int32(0)))
        n = lane // nb + 1
        arc = _bpermute(blk + nb, pinc) - _bpermute(blk + nb - n, pinc)
        rcp = fx.Int32(_RCP16[nb])
        for d in range_constexpr(2, nb):
            rcp = (n + 1 == d).select(fx.Int32(_RCP16[d]), rcp)
        reach = fx.min(n + 1, fx.Int32(nb))
        tm = ((arc + reach - 1) * rcp) >> 16
        for off in range_constexpr(6):
            tm = fx.max(tm, _bpermute(lane ^ (1 << off), tm))
        flow = arc - n * tm
        for off in range_constexpr(3, 6):
            flow = fx.max(flow, _bpermute(lane ^ (1 << off), flow))
        flow = fx.max(flow, fx.Int32(0))
        hw = h1.select(mw[1], mw[0])
        # lanes [0, 32): this rank's block, [32, 64): block rank - 1's
        j = lane % blk_e
        w_l = fx.Int32(sc[(lane < blk_e).select(rank, prev) * blk_e + j])
        for side in range_constexpr(2):
            b = prev if side else rank
            hm = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(hw), fx.as_ir_value(b)))
            f_b = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(flow), fx.as_ir_value(b)))
            left = _ballot((lane // blk_e == side) & (w_l > 0) & (((hm >> j) & 1) != fx.Int32(0)))
            pos, wj = [], []
            for _ in range_constexpr(8):
                p = _ctpop64((left & (fx.Int64(0) - left)) - fx.Int64(1)) & 63  # the lowest candidate's lane
                some = left != fx.Int64(0)
                v = fx.Int32(fx.rocdl.readlane(T.i32, fx.as_ir_value(w_l), fx.as_ir_value(p)))
                wj.append(some.select(v, fx.Int32(0)))
                pos.append(some.select(fx.Int64(1) << fx.Int64(p % blk_e), fx.Int64(0)))
                left = left & (left - fx.Int64(1))
            # the 256 subsets, 4 a lane: bits 0-5 the lane, bits 6-7 the round
            part = fx.Int32(0)
            for q in range_constexpr(6):
                part = part + (((lane >> q) & 1) != fx.Int32(0)).select(wj[q], fx.Int32(0))
            best = fx.Int32(0x7FFFFFFF)
            for r in range_constexpr(4):
                d = part - f_b
                if const_expr(r & 1):
                    d = d + wj[6]
                if const_expr(r & 2):
                    d = d + wj[7]
                best = fx.min(best, (fx.max(d, fx.Int32(0) - d) << 8) | (r << 6) | lane)
            for sh in range_constexpr(6):
                best = fx.min(best, best.shuffle_xor(1 << sh, 64))
            mv = fx.Int64(0)
            for q in range_constexpr(8):
                mv = mv | (((best >> q) & 1) != fx.Int32(0)).select(pos[q], fx.Int64(0))
            if lane == 0:
                pv[side] = fx.Int32(mv)
    fx.gpu.barrier()
    # one thread an expert (THREADS == RING_E)
    b = tx // blk_e
    mv_own = ((fx.Int32(pv[0]) >> i) & 1) != fx.Int32(0)
    mv_prev = ((fx.Int32(pv[1]) >> i) & 1) != fx.Int32(0)
    slot = h1.select(sw[1], sw[0])
    m1 = (b == prev).select(mv_prev.select(blk_e + slot, fx.Int32(-1)), fx.Int32(-1))
    mine = (b == rank).select(mv_own.select(fx.Int32(-1), i), m1)
    smem.emap.ptr[tx] = mine
    if (n_e != 0) & (mine >= 0):
        _atomic_agent(llvm.AtomicBinOp.add, _tensor_addr(RING) + fx.Int64(T_COUNT + layer * RING_E + tx) * 4, 1)
    fx.gpu.barrier()


@functools.cache
@launcher
def compile_sort(*, block_m, max_tokens, quant=False, ne=E, ring=False, by_cost=False):
    """Workgroup 0: histogram, padded-count scan and placement of at most ``max_tokens * 8`` pairs into blocks of
    ``block_m`` rows. Outputs: ``ids[row] = token | slot << 24`` (padding rows: token ``n_tokens``), ``w[row]``
    (padding 0), ``eids[block]``, ``nv[0]`` = padded row count. Rows of an expert come out in LDS-atomic arrival
    order; a pair owns its GEMM2 output row, so the order cannot change any bit. ``quant``: workgroups 1..n_tokens
    quantize the bf16 activation rows ``X`` into ``XQ`` / ``XS`` (``_quant_tile``) in the same launch. ``ring``: ids
    are global; workgroup 0 first plans the step's ring placement from the table ``RING`` of MoE layer ``layer``
    (``_ring_plan``, ``by_cost``: ``_ring_plan_cost``; rank ``e_off // RING_BLOCK``), writes every pair's local slot
    (-1: another rank runs it) to ``RID`` and adds the picked experts it runs to the layer's counts."""
    assert block_m in (16, 32, 64, 128)
    pairs = max_tokens * TOPK
    ppt = (pairs + THREADS - 1) // THREADS
    assert ne <= NE_MAX
    nb = max_blocks(max_tokens, block_m, ne)
    ms = nb * block_m
    shift = block_m.bit_length() - 1
    name = f"moe_sort_e{ne}_top8_bm{block_m}_ppt{ppt}" + ("_quant" if quant else "") + ("_ring" if ring else "")
    if by_cost:
        assert ring and block_m == 16 and max_tokens <= 256  # the total weight stays below 2^13 (``_RCP16``)
        name += "_cost"

    @fx.struct
    class Shared:
        count: fx.Array[fx.Int32, NE_MAX + 1]
        start: fx.Array[fx.Int32, 64]
        nvs: fx.Array[fx.Int32, 4]
        ids: fx.Array[fx.Int32, ms + 1]
        wts: fx.Array[fx.Int32, ms + 1]
        blk: fx.Array[fx.Int32, nb + 1]
        flag: fx.Array[fx.Int32, RING_E if ring else 1]
        emap: fx.Array[fx.Int32, RING_E if ring else 1]
        pv: fx.Array[fx.Int32, 4 if ring else 1]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, RING: fx.Tensor, RID: fx.Tensor,
               n_tok: fx.Int32, e_off: fx.Int32, layer: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        bid = fx.Int32(fx.block_idx.x)
        if bid == 0:
            lane = tx % 64
            wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
            count, start, ids, wts, blk = smem.count.ptr, smem.start.ptr, smem.ids.ptr, smem.wts.ptr, smem.blk.ptr
            n_pairs = n_tok * TOPK
            ids_r = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=ms * 4)
            w_r = buffer_ops.create_buffer_resource(WT, max_size=False, num_records_bytes=ms * 4)
            e_r = buffer_ops.create_buffer_resource(EIDS, max_size=False, num_records_bytes=nb * 4)
            pr = []
            if const_expr(ring):
                tids = []
                for k in range_constexpr(ppt):
                    p = tx + k * THREADS
                    tids.append(fx.Int32(TID[(p < n_pairs).select(p, n_pairs - 1)]))
                if const_expr(by_cost):
                    _ring_plan_cost(smem, RING, tids, n_pairs, e_off, layer, tx, wave)
                else:
                    _ring_plan(smem, RING, tids, n_pairs, e_off, layer, tx, wave)
            for k in range_constexpr(ppt):
                p = tx + k * THREADS
                pc = (p < n_pairs).select(p, n_pairs - 1)
                if const_expr(ring):
                    live = (tids[k] >= 0) & (tids[k] < RING_E)
                    e_p = live.select(fx.Int32(smem.emap.ptr[live.select(tids[k], fx.Int32(0))]), fx.Int32(-1))
                    if p < n_pairs:
                        RID[p] = e_p
                else:
                    e_p = fx.Int32(TID[pc]) - e_off
                valid = (p < n_pairs) & (e_p >= 0) & (e_p < ne)  # an id outside [0, ne) is not routed here
                pr.append((p, valid, e_p, fx.Float32(TW[pc])))
            for j in range_constexpr((ms + 1 + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                if r < ms + 1:
                    ids[r] = n_tok
                    wts[r] = 0
            if tx < NE_MAX + 1:
                count[tx] = 0
            fx.gpu.barrier()
            ranks = [_lds_atomic_add_i32(count + v.select(e, fx.Int32(ne)), 1) for _, v, e, _w in pr]
            fx.gpu.barrier()
            if wave == 0:
                c = (lane < ne).select(fx.Int32(count[lane]), fx.Int32(0))
                padded = (c + (block_m - 1)) & ~(block_m - 1)
                end = _wave_incl_scan(padded)
                start[lane] = end - padded
                if lane == 63:
                    NV[0] = end
                    smem.nvs.ptr[0] = end
            fx.gpu.barrier()
            for k, (p, valid, e, w) in enumerate(pr):
                r = valid.select(fx.Int32(start[valid.select(e, fx.Int32(0))]) + ranks[k], fx.Int32(ms))
                ids[r] = ((p // TOPK) & 0x00FFFFFF) | ((p % TOPK) << 24)
                wts[r] = w.bitcast(fx.Int32)
                first = valid & ((r & (block_m - 1)) == 0)
                blk[first.select(r >> shift, fx.Int32(nb))] = e
            fx.gpu.barrier()
            nv = fx.Int32(smem.nvs.ptr[0])
            for j in range_constexpr((ms + THREADS - 1) // THREADS):
                r = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(ids[r]), ids_r, r, mask=r < nv)
                buffer_ops.buffer_store(fx.Int32(wts[r]), w_r, r, mask=r < nv)
            for j in range_constexpr((nb + THREADS - 1) // THREADS):
                b = tx + j * THREADS
                buffer_ops.buffer_store(fx.Int32(blk[b]), e_r, b, mask=b < (nv >> shift))
        else:
            if const_expr(quant):
                _quant_tile(bid - 1, X, XQ, XS, n_tok)

    @flyc.jit
    def launch_sort(TID: fx.Tensor, TW: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
                    X: fx.Tensor, XQ: fx.Tensor, XS: fx.Tensor, RING: fx.Tensor, RID: fx.Tensor,
                    n_tok: fx.Int32, e_off: fx.Int32, layer: fx.Int32, stream: fx.Stream):
        kernel(TID, TW, IDS, WT, EIDS, NV, X, XQ, XS, RING, RID, n_tok, e_off, layer).launch(
            grid=((1 + n_tok) if quant else 1, 1, 1), block=(THREADS, 1, 1), stream=stream)
    launch_sort.kernel_name = name
    return launch_sort
