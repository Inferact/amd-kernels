# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""H 6144 / I 3072 prefill gate/up MXFP4 GEMM (e2m1 x e2m1) on 256-row sort blocks,
persistent: the fp4 form of the MXFP8 entry's ``gemm1_prefill_h6144_i3072_persistent``
(same tile map, claims, next-tile
prologue under the epilogue, row-stationary MFMA order, swiglu-OAI epilogue). Each
half step's vmcnt / lgkmcnt wait is also issued as the last interleave thunk of the
MFMA group before it (the barrier keeps its own), so it overlaps MFMA execution.

    h[row, :] = swiglu_oai(x[tok] @ W_gate[e]^T, x[tok] @ W_up[e]^T)
    OUT_Q[row, :], OUT_scale[row, :] = mxfp4_quant(h[row, :])     (per 32 cols)

x and W13 rows are packed e2m1 (K/2 bytes): a 128-B K-step holds 256 K, each tile
pair takes two 16x16x128 fp4 MFMAs per step (``gemm2_prefill_h6144_i3072``'s
``Mfma16x16x128Fp4``, 4-wave structure following ROCm/FlyDSL
https://github.com/ROCm/FlyDSL ``kernels/gemm/fp4_gemm_4wave.py``), and every step
consumes one 256-B scale block, gathered three steps ahead every step (the prologue
gathers blocks 0-2). W13 follows ROCm/aiter's ``shuffle_weight (16, 16)`` layout
(https://github.com/ROCm/aiter, ``aiter/ops/shuffle.py``: gate rows, then up rows);
its ``e8m0_shuffle`` scales (``aiter/utility/fp4_utils.py``) are repacked
gate/up-interleaved (``interleave_w13_scales``: 32-row groups = 16 gate + 16 up rows).
The epilogue quantizes h directly from f32 with Quark even e8m0 and RNE e2m1 by
``v_cvt_scalef32_pk_fp4_f32`` (no intermediate bf16 rounding), and
stores one dword (8 e2m1) per lane after a permlane16 swap; the scales keep the
sorted ``e8m0_shuffle`` layout.

Layouts (bytes):
  A         [n_tokens, H/2]                 per-token e2m1
  A_scale   [pad32(max_sorted), H/32]       sorted rows, e8m0-shuffled
  W13       [E, 2I, H/2]                    gate then up rows, shuffle_weight (16, 16)
  W13_sc    [E*2I, H/32]                    gate/up-interleaved e8m0_shuffle
  OUT_Q     [num_m_blocks*BLOCK_M, I/2]     sorted rows, e2m1
  OUT_sc    [pad32(num_m_blocks*BLOCK_M), I/32]  sorted rows, e8m0-shuffled

Run-to-run bitwise.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from .common.epilogue import _maxf_nn
from .common.loaders import (
    _N_WAVES,
    _SCALE_A_REGION,
    _SCALE_B_REGION,
    _SCALE_LDS_BYTES,
    _SCALE_SLOTS,
    G2SLoaderAsm,
    S2RLoader128B,
    ScaleGatherMoE,
    ScaleLoaderLDS,
    _as_f32,
    _bits,
    _Buf,
    _flat_frag,
    _g2s_thunks,
    _min,
    _permlane16_swap,
    _riffle,
    _s2r_thunks,
    _swizzled_col,
    _unflat_frag,
    wait_barrier,
)
from .common.tile_map import CLAIM_COUNTERS
from .gemm2_prefill_h6144_i3072 import Mfma16x16x128Fp4
from .common.mfma_helpers import (
    _G2SCM,
    _MFMA_RESULT_WAIT,
    BLOCK_K,
    SWIGLU_ALPHA,
    SWIGLU_LIMIT,
    _fmax3_abs,
    _fmed3,
)
from .common.mfma_order import row_stationary_order


class MfmaRowStationaryFp4(Mfma16x16x128Fp4):
    """``Mfma16x16x128Fp4`` issuing each half's quadrant row by row."""

    def _order(self):
        return row_stationary_order(self.n_tiles_a, self.n_tiles_b)


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> 2 e2m1 into byte ``sel``."""
    return fx.Int32(
        _llvm.call_intrinsic(
            _T.i32,
            "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
            [
                fx.as_ir_value(old),
                fx.as_ir_value(a),
                fx.as_ir_value(b),
                fx.as_ir_value(scale_f32),
                fx.as_ir_value(fx.Int32(sel)),
            ],
            [],
            [],
        )
    )


def _fmin_nn(a, b):
    """v_min_f32 with nnan. The select-based clamp lowers to minnum on a
    canonicalized input (one extra ``v_max x, x`` per value); without NaN inputs
    (an MFMA accumulator holds no signalling NaN) the value is the same."""
    fm = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _swiglu_oai_x4(gs, us):
    """``mxfp8.gemm1_prefill_h6144_i3072._swiglu_oai`` on four values, op for op (the
    same fp32 values): the multiplies and adds as v_pk_mul_f32 / v_pk_add_f32 on
    two pairs, the clamp on g as ``_fmin_nn``, and the two pairs interleaved in
    program order so a v_exp / v_rcp sits next to the other pair's work, not
    right after the packed op that produces its input (gfx950 puts a wait state
    between them). The MXFP8 h6144_i3072 gemm1's epilogue form (f7dc0dd4d2)."""
    lim = fx.Float32(SWIGLU_LIMIT)
    nlim = fx.Float32(-SWIGLU_LIMIT)
    g = [
        Vec.from_elements(
            [_fmin_nn(gs[2 * q], lim), _fmin_nn(gs[2 * q + 1], lim)], fx.Float32
        )
        for q in range(2)
    ]
    u = [
        Vec.from_elements(
            [_fmed3(us[2 * q], nlim, lim), _fmed3(us[2 * q + 1], nlim, lim)], fx.Float32
        )
        for q in range(2)
    ]
    t = [g[q] * fx.Float32(SWIGLU_ALPHA) for q in range(2)]
    t = [t[q] * fx.Float32(-1.4426950408889634) for q in range(2)]
    e = [
        fx.Float32(_rocdl.exp2(_T.f32, fx.as_ir_value(fx.Float32(t[q][k]))))
        for k in range(2)
        for q in range(2)
    ]  # order e00 e10 e01 e11
    d = [
        Vec.from_elements([e[q], e[2 + q]], fx.Float32) + fx.Float32(1.0)
        for q in range(2)
    ]
    r = [
        fx.Float32(_rocdl.rcp(_T.f32, fx.as_ir_value(fx.Float32(d[q][k]))))
        for k in range(2)
        for q in range(2)
    ]
    u1 = [u[q] + fx.Float32(1.0) for q in range(2)]
    gs_ = [g[q] * Vec.from_elements([r[q], r[2 + q]], fx.Float32) for q in range(2)]
    h = [gs_[q] * u1[q] for q in range(2)]
    return [fx.Float32(h[q][k]) for q in range(2) for k in range(2)]


def _permlane32_swap(d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = _rocdl.permlane32_swap(
        pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False
    )
    return fx.Int32(_llvm.extractvalue(_T.i32, res, [0])), fx.Int32(
        _llvm.extractvalue(_T.i32, res, [1])
    )


def _e8m0_even_e2m1(amax):
    """Quark FP4 even scale of a nonnegative f32 amax, exponent byte >= 1.

    Quark even_round adds half an E2M1 mantissa ULP (0x200000) before
    extracting the exponent and subtracting the element's maximum exponent 2.
    Fold that subtraction into the bias, using a signed shift for tiny inputs.
    """
    t = (_bits(amax) - fx.Int32(0xE00000)) >> 23
    return (t > fx.Int32(1)).select(t, fx.Int32(1))


def _e8m0_pair(amax_a, amax_b):
    """The e8m0 of two row tiles (ti 2 tp, 2 tp + 1) from their per-lane amaxes:
    a permlane16 swap of a with b puts rows (0, 1) / (2, 3) of each side by side,
    a permlane32 swap of that with a copy gives a in rows 0 / 2 and b in rows
    1 / 3, one e8m0 per lane covers both tiles, and a permlane16 swap of it with
    a copy broadcasts each tile's to all rows. Per tile the same max over the
    same 4 lanes (l, l ^ 16, l ^ 32, l ^ 48) as two shuffle_xor steps (max is
    exact and order-free)."""
    x, y = _permlane16_swap(_bits(amax_a), _bits(amax_b))
    m = _maxf_nn(_as_f32(x), _as_f32(y))
    x, y = _permlane32_swap(_bits(m), _bits(m))
    e = _e8m0_even_e2m1(_maxf_nn(_as_f32(x), _as_f32(y)))
    return _permlane16_swap(e, e)


N_XCDS = 8
# the per-XCD claim counters: the tile map table's last entries
assert CLAIM_COUNTERS >= N_XCDS


def _cu_count() -> int:
    import os

    import torch

    if os.environ.get("FLYDSL_COMPILE_ONLY") == "1":
        # CPU compile-only warm has no GPU; the CU count only sets the launch
        # grid (the kernel body is grid-independent). gfx950 = 8 XCDs x 32 CUs.
        return 256
    return torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count


def _buffer_atomic_add(rsrc, voffset_bytes, value):
    """``old = rsrc[voffset]; rsrc[voffset] += value`` (i32, per lane; lanes with an
    out-of-range offset do nothing and return 0)."""
    return fx.Int32(
        _llvm.call_intrinsic(
            _T.i32,
            "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
            [
                fx.as_ir_value(fx.Int32(value)),
                fx.as_ir_value(rsrc),
                fx.as_ir_value(fx.Int32(voffset_bytes)),
                fx.as_ir_value(fx.Int32(0)),
                fx.as_ir_value(fx.Int32(0)),
            ],
            [],
            [],
        )
    )


def compile_moe_gemm1_mxfp4_h6144_i3072_persistent(
    *,
    H: int,
    I: int,  # noqa: E741
    E: int,
    BLOCK_M: int = 256,
):
    """Persistent grouped MXFP4 gemm1 for one (H, I, E) on 256-row sort blocks; the
    launch takes the MXFP8 ``gemm1_prefill_h6144_i3072_persistent``'s arguments (``grid_size`` = the
    tile map table size) and runs one workgroup per CU."""
    assert BLOCK_M == 256
    N_CTAS = _cu_count()
    assert N_CTAS % N_XCDS == 0, N_CTAS
    K = H
    BLOCK_K_BYTES = BLOCK_K
    BLOCK_N = 256  # 128 gate cols + the matching 128 up cols
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    N_TILES_A = LDS_BLOCK_M // 2 // 16  # 16-row tiles per wave per LDS half
    N_TILES_B = LDS_BLOCK_N // 2 // 16  # = 4

    assert K % 256 == 0 and I % LDS_BLOCK_N == 0
    K_ITERS = (K // 2) // BLOCK_K  # fp4: 256 K per 128-B step
    UNROLL = 4 if (K_ITERS - 4) % 4 == 0 else 2
    assert K_ITERS >= 4 and (K_ITERS - 4) % UNROLL == 0, K_ITERS
    N_ACCUMS = N_TILES_A * N_TILES_B
    K_BYTES = K // 2
    N_BITS = (I // 128 - 1).bit_length()
    N0 = I // 16  # 16-column (gate + up) groups per expert

    a_lds_size = LDS_BLOCK_M * BLOCK_K_BYTES  # 16 KB
    b_lds_size = LDS_BLOCK_N * BLOCK_K_BYTES  # 16 KB
    A_BUFS = 4 * a_lds_size
    LDS_TILES_BYTES = A_BUFS + 4 * b_lds_size

    A_WAVE_GROUPS = N_TILES_A // 2  # groups per wave per LDS half
    A_HALF_GROUPS = LDS_BLOCK_M // 32
    B_WAVE_GROUPS = 4  # consecutive groups per wave quarter
    B_HALF_GROUPS = 2  # quarter block b -> group G + b (via (b//2)*2 + b%2)
    SCALE_COLS_OUT = I // 32  # e8m0 per output row
    OUT_SC_BLOCKS_PER_ROW32 = SCALE_COLS_OUT // 8
    W_BYTES = (2 * I) * K_BYTES
    assert W_BYTES <= 0xFFFFFFFF, "buffer resources address 4 GB"

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, LDS_TILES_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, _SCALE_LDS_BYTES, 16]
        claim: fx.Array[fx.Int32, 4, 16]

    @flyc.kernel(name="kernel_gemm1_mxfp4_even_h6144_i3072_persistent")
    def kernel_gemm1_mxfp4_h6144_i3072_persistent(
        A: fx.Tensor,
        W13: fx.Tensor,
        OUT_Q: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        OUT_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid_size: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _base_ptr = lds.all_lds.ptr
        claim_slot = lds.claim.ptr

        a_cur0 = _Buf(_base_ptr, 0 * a_lds_size)
        a_cur1 = _Buf(_base_ptr, 1 * a_lds_size)
        a_next0 = _Buf(_base_ptr, 2 * a_lds_size)
        a_next1 = _Buf(_base_ptr, 3 * a_lds_size)
        b_cur0 = _Buf(_base_ptr, A_BUFS + 0 * b_lds_size)
        b_cur1 = _Buf(_base_ptr, A_BUFS + 1 * b_lds_size)
        b_next0 = _Buf(_base_ptr, A_BUFS + 2 * b_lds_size)
        b_next1 = _Buf(_base_ptr, A_BUFS + 3 * b_lds_size)
        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        tid = fx.thread_idx.x
        lane_id = tid % 64
        wave_id = tid // 64
        wave_i = wave_id // 2
        wave_j = wave_id % 2

        ids_rsrc = buffer_ops.create_buffer_resource(
            sorted_ids, max_size=False, num_records_bytes=num_m_blocks * (BLOCK_M * 4)
        )
        eid_rsrc = buffer_ops.create_buffer_resource(
            sorted_expert_ids, max_size=False, num_records_bytes=num_m_blocks * 4
        )
        # tile_map[grid_size] = valid entries; XCD x (workgroup w runs on XCD w % 8)
        # owns the run [x * per_xcd, min((x + 1) * per_xcd, valid)) and claims it
        # through tile_map[grid_size - CLAIM_COUNTERS + x] (-1 from the tile map)
        tm_rsrc = buffer_ops.create_buffer_resource(
            tile_map_t, max_size=False, num_records_bytes=(grid_size + 1) * 4
        )
        xcd = fx.block_idx.x % N_XCDS
        n_valid = fx.Int32(
            buffer_ops.buffer_load(
                tm_rsrc, grid_size, vec_width=1, dtype=fx.Int32, is_scalar=True
            )
        )
        per_xcd = (n_valid + fx.Int32(N_XCDS - 1)) // fx.Int32(N_XCDS)
        run_lo = xcd * per_xcd
        run_n = _min(per_xcd, n_valid - run_lo)
        # only thread 0 is in range: one claim per workgroup
        claim_off = (tid == 0).select(
            (grid_size - CLAIM_COUNTERS + xcd) * fx.Int32(4), fx.Int32(0x7FFFFFF0)
        )

        def _entry_of(c):
            """Tile-map entry of a claimed counter value c (uniform; run index
            c + 1), -1 past the run."""
            t = c + fx.Int32(1)
            ok = t < run_n
            e = fx.Int32(
                buffer_ops.buffer_load(
                    tm_rsrc,
                    ok.select(run_lo + t, fx.Int32(0)),
                    vec_width=1,
                    dtype=fx.Int32,
                    is_scalar=True,
                )
            )
            return ok.select(e, fx.Int32(-1))

        def _expert_of(entry):
            tile_i = (entry >= 0).select(entry >> N_BITS, fx.Int32(0))
            return fx.Int32(
                buffer_ops.buffer_load(
                    eid_rsrc, tile_i, vec_width=1, dtype=fx.Int32, is_scalar=True
                )
            )

        def _a_offsets(entry):
            """Per-lane gathered A offsets of both LDS halves (sorted ids loads)."""
            m_base = (entry >= 0).select(entry >> N_BITS, fx.Int32(0)) * BLOCK_M
            offs = []
            for half in range_constexpr(2):
                for rnd in range_constexpr(N_TILES_A):
                    row = lane_id // 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
                    col = (lane_id % 8) * 16
                    sid = fx.Int32(
                        buffer_ops.buffer_load(
                            ids_rsrc,
                            m_base + half * LDS_BLOCK_M + row,
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    )
                    # padded rows: tok == n_tokens -> OOB -> zeros
                    tok = sid & fx.Int32(0x00FFFFFF)
                    offs.append(tok * fx.Int32(K_BYTES) + _swizzled_col(row, col))
            return offs

        class _Tile:
            """Loaders and addresses of one tile (entry, its expert, its A offsets)."""

            def __init__(self, entry, expert, a_offs, live=True):
                """``live`` False: every load of the tile is out of range (no memory
                traffic; the loop exits before anything reads the LDS)."""
                self.entry = entry
                tile_i = entry >> N_BITS
                self.tile_j = entry & ((1 << N_BITS) - 1)
                self.m_base = tile_i * BLOCK_M
                weight_group0 = self.tile_j * fx.Int32(LDS_BLOCK_N // 16)
                group0 = expert * fx.Int32(N0) + weight_group0

                def _b_offsets(gu):
                    offs = []
                    for rnd in range_constexpr(N_TILES_B):
                        row = lane_id % 8 + wave_id * 8 + rnd * (_N_WAVES * 8)
                        col = (lane_id // 8) * 16
                        # aiter's gate/up-separated W13: up block = gate block + I/16
                        blk = weight_group0 + fx.Int32(row // 16 + gu * (I // 16))
                        offs.append(
                            blk * fx.Int32(K_BYTES * 16)
                            + fx.Int32(
                                (row % 16) * 16
                                + (col // 64) * 1024
                                + ((col % 64) // 16) * 256
                                + (col % 16)
                            )
                        )
                    return offs

                self.scale_gather = ScaleGatherMoE(
                    A_scale,
                    W13_scale,
                    K,
                    lane_id,
                    wave_id,
                    lds.scale_lds.ptr,
                    a_scale_bytes * live,
                    E * 2 * I * (K // 32) * live,
                    A_WAVE_GROUPS,
                    A_HALF_GROUPS,
                    B_WAVE_GROUPS,
                    B_HALF_GROUPS,
                )
                self.scale_gather.set_wave_base(self.m_base, group0 * fx.Int32(32))
                a_rsrc = buffer_ops.create_buffer_resource(
                    A, max_size=False, num_records_bytes=n_tokens * K_BYTES * live
                )
                b_rsrc = buffer_ops.create_buffer_resource(
                    W13,
                    max_size=False,
                    num_records_bytes=fx.Int32(W_BYTES) * live,
                    base_byte_offset=fx.Int64(expert) * W_BYTES,
                )
                self.a0 = G2SLoaderAsm(a_rsrc, a_offs[:N_TILES_A], N_TILES_A, wave_id)
                self.a1 = G2SLoaderAsm(a_rsrc, a_offs[N_TILES_A:], N_TILES_A, wave_id)
                self.b0 = _G2SCM(b_rsrc, _b_offsets(0), N_TILES_B, wave_id, cm=" nt")
                self.b1 = _G2SCM(b_rsrc, _b_offsets(1), N_TILES_B, wave_id, cm=" nt")
                for ld in (self.a0, self.a1, self.b0, self.b1):
                    ld.set_wave_base(_base_ptr)

            def prologue_groups(self):
                """Scale blocks 0, 1 and K-steps 0, 1 into the cur / next buffers, in
                the issue order the loop-top waits count, as groups of thunks (a
                loader's steps stay together: they chain m0)."""
                sg = self.scale_gather
                return [
                    [
                        lambda: sg.gather(0, _slot(0)),
                        lambda: sg.gather(1, _slot(1)),
                        lambda: sg.gather(2, _slot(2)),
                    ],
                    [lambda: self.a0.load(a_cur0, fx.Int32(0 * A_K_STEP))],
                    [lambda: self.b0.load(b_cur0, fx.Int32(0 * B_K_STEP))],
                    [lambda: self.b1.load(b_cur1, fx.Int32(0 * B_K_STEP))],
                    [lambda: self.a1.load(a_cur1, fx.Int32(0 * A_K_STEP))],
                    [lambda: self.a0.load(a_next0, fx.Int32(1 * A_K_STEP))],
                    [lambda: self.b0.load(b_next0, fx.Int32(1 * B_K_STEP))],
                    [lambda: self.b1.load(b_next1, fx.Int32(1 * B_K_STEP))],
                    [lambda: self.a1.load(a_next1, fx.Int32(1 * A_K_STEP))],
                ]

            def prologue(self):
                for grp in self.prologue_groups():
                    for th in grp:
                        th()

        A_K_STEP = BLOCK_K_BYTES
        B_K_STEP = 2 * 1024  # 128 B of K = two 1 KB blocks

        def _slot(g):
            return fx.Int32(g) % fx.Int32(_SCALE_SLOTS)

        _scale_base_ptr = lds.scale_lds.ptr

        def _publish(i, v):
            """LDS claim word i <- v (thread 0 hands a claimed index to the waves)."""
            claim_slot[i] = v

        out_rsrc = buffer_ops.create_buffer_resource(
            OUT_Q, max_size=False, num_records_bytes=num_m_blocks * (BLOCK_M * (I // 2))
        )
        osc_rsrc = buffer_ops.create_buffer_resource(
            OUT_scale,
            max_size=False,
            num_records_bytes=num_m_blocks * (BLOCK_M * SCALE_COLS_OUT),
        )
        g = lane_id // 16
        r16 = lane_id % 16

        # ---- first claim (exposed once per workgroup) ----
        first = _buffer_atomic_add(tm_rsrc, claim_off, 1)
        if tid == 0:
            _publish(0, first)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        entry = _entry_of(
            fx.Int32(
                _rocdl.readfirstlane(_T.i32, fx.as_ir_value(fx.Int32(claim_slot[0])))
            )
        )
        expert = _expert_of(entry)
        a_offs = _a_offsets(entry)
        if entry >= 0:
            _Tile(entry, expert, a_offs).prologue()

        def _run_tile(entry, expert, a_offs):
            """One tile (its prologue already issued); claims, prepares and issues
            the next tile's prologue and returns its (entry, expert, A offsets). The
            tile's objects live here: pre-loop objects whose methods the loop body
            called would become loop-carried state of the scf.while."""
            tile = _Tile(entry, expert, a_offs)
            a0_g2s, a1_g2s, b0_g2s, b1_g2s = tile.a0, tile.a1, tile.b0, tile.b1
            scale_gather = tile.scale_gather
            a_scale_ld = ScaleLoaderLDS(
                N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
            )
            b_scale_ld = ScaleLoaderLDS(
                N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
            )
            a_s2r = S2RLoader128B(wave_i, N_TILES_A)
            b_s2r = S2RLoader128B(wave_j, N_TILES_B)
            mfma = MfmaRowStationaryFp4(N_TILES_A, N_TILES_B)

            # gathers + a_cur0 landed: b0/b1/a1 + the 4 next batches may fly
            wait_barrier((3 * N_TILES_A) + (4 * N_TILES_B))
            a0_frag = a_s2r.load(a_cur0)
            # b_cur0 AND b_cur1 landed: a1 + the 4 next batches may fly
            wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))
            b0_frag = b_s2r.load(b_cur0, preshuffled=True)
            b1_frag = b_s2r.load(b_cur1, preshuffled=True)

            sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0))
            sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0))
            sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0 + sc0_sbC1)

            def _top_vmcnt(k2):
                return 2 * N_TILES_A + 2 * N_TILES_B + 1  # fp4: a gather every step

            def _seg2_vmcnt(k2):
                return 2 * N_TILES_A + N_TILES_B + 1

            _STEP0_VMCNT = 2 * N_TILES_A + 2 * N_TILES_B
            _STEP0_SEG2_VMCNT = 2 * N_TILES_A + N_TILES_B

            def _read_scale_thunks(kc_idx, holder):
                s = _slot(fx.Int32(kc_idx))

                def _r(dst, ld, half, _s=s):
                    holder[dst] = ld.read_half(_s, half)

                return [
                    lambda: _r(0, a_scale_ld, 0),
                    lambda: _r(1, a_scale_ld, 1),
                    lambda: _r(2, b_scale_ld, 0),
                    lambda: _r(3, b_scale_ld, 1),
                ]

            def _one_step(
                kc,
                k2,
                a0f,
                b0f,
                b1f_in,
                sc,
                accs,
                bufs,
                zero_acc=False,
                top_vmcnt=None,
                seg2_vmcnt=None,
            ):
                kc_i = fx.Int32(kc)
                top_vmcnt = _top_vmcnt(k2) if top_vmcnt is None else top_vmcnt
                seg2_vmcnt = _seg2_vmcnt(k2) if seg2_vmcnt is None else seg2_vmcnt
                ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
                saR0, saR1, sbC = sc
                c00f, c01f, c10f, c11f = accs

                _a1 = [None] * N_TILES_A
                _a0n = [None] * N_TILES_A
                _b0n = [None] * N_TILES_B
                _b1n = [None] * N_TILES_B
                a_off = (kc_i + fx.Int32(2)) * fx.Int32(A_K_STEP)
                b_off = (kc_i + fx.Int32(2)) * fx.Int32(B_K_STEP)

                _scn = [None, None, None, None]  # type: list
                _rd_scn = _read_scale_thunks(kc_i + fx.Int32(1), _scn)
                _gk = _min(kc_i + fx.Int32(3), fx.Int32(K_ITERS - 1))
                _sc_gather = [lambda: scale_gather.gather(_gk, _slot(_gk))]

                wait_barrier(top_vmcnt)
                il = (
                    _riffle(
                        _g2s_thunks(a0_g2s, ac0, a_off, N_TILES_A),
                        _s2r_thunks(a_s2r, ac1, _a1, N_TILES_A, False),
                    )
                    + _rd_scn[:2]
                )
                c00f = mfma.call(
                    a0f, b0f, c00f, saR0, sbC, 0, k2, interleave=il, zero_acc=zero_acc
                )

                il = _riffle(_g2s_thunks(b0_g2s, bc0, b_off, N_TILES_B), _rd_scn[2:])
                # the second half's wait issued under c01f's MFMAs (the barrier
                # keeps its own): the wait overlaps MFMA execution
                il += [lambda: fx.rocdl.s_waitcnt(vmcnt=seg2_vmcnt, lgkmcnt=0)]
                c01f = mfma.call(
                    a0f,
                    b1f_in,
                    c01f,
                    saR0,
                    sbC,
                    1,
                    k2,
                    interleave=il,
                    zero_acc=zero_acc,
                )
                a1f = _a1

                wait_barrier(seg2_vmcnt)
                il = (
                    _riffle(
                        _g2s_thunks(b1_g2s, bc1, b_off, N_TILES_B),
                        _s2r_thunks(a_s2r, an0, _a0n, N_TILES_A, False),
                    )
                    + _sc_gather
                )
                c10f = mfma.call(
                    a1f, b0f, c10f, saR1, sbC, 0, k2, interleave=il, zero_acc=zero_acc
                )
                a0nf = _a0n

                il = _riffle(
                    _g2s_thunks(a1_g2s, ac1, a_off, N_TILES_A),
                    _s2r_thunks(b_s2r, bn0, _b0n, N_TILES_B, True)
                    + _s2r_thunks(b_s2r, bn1, _b1n, N_TILES_B, True),
                )
                # likewise the next step's top wait under c11f's MFMAs
                il += [lambda: fx.rocdl.s_waitcnt(vmcnt=_top_vmcnt(1 - k2), lgkmcnt=0)]
                c11f = mfma.call(
                    a1f,
                    b1f_in,
                    c11f,
                    saR1,
                    sbC,
                    1,
                    k2,
                    interleave=il,
                    zero_acc=zero_acc,
                )
                b0nf = _b0n
                b1nf = _b1n

                sc_next = (_scn[0], _scn[1], _scn[2] + _scn[3])
                new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
                return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

            def _swap_bufs(bufs):
                ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
                return (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)

            n_a = 2 * N_TILES_A
            n_b = 2 * N_TILES_B
            n_ga = N_TILES_A // 2
            n_sc = 2 * n_ga + N_TILES_B
            _R = fx.as_ir_value

            def _flat_sc(sc):
                saR0, saR1, sbC = sc
                return (
                    [_R(v) for v in saR0] + [_R(v) for v in saR1] + [_R(v) for v in sbC]
                )

            def _unflat_sc(flat):
                o = 0
                saR0 = list(flat[o : o + n_ga])
                o += n_ga
                saR1 = list(flat[o : o + n_ga])
                o += n_ga
                sbC = list(flat[o : o + N_TILES_B])
                return (saR0, saR1, sbC)

            _accs0 = tuple([None] * N_ACCUMS for _ in range(4))
            a0f, b0f, b1f, sc, accs, _ = _one_step(
                0,
                0,
                a0_frag,
                b0_frag,
                b1_frag,
                sc0,
                _accs0,
                bufs0,
                zero_acc=True,
                top_vmcnt=_STEP0_VMCNT,
                seg2_vmcnt=_STEP0_SEG2_VMCNT,
            )
            a0f, b0f, b1f, sc, accs, _ = _one_step(
                1, 1, a0f, b0f, b1f, sc, accs, _swap_bufs(bufs0)
            )

            init_state = (
                _flat_frag(a0f)
                + _flat_frag(b0f)
                + _flat_frag(b1f)
                + _flat_sc(sc)
                + [_R(x) for x in accs[0]]
                + [_R(x) for x in accs[1]]
                + [_R(x) for x in accs[2]]
                + [_R(x) for x in accs[3]]
            )
            for kk, state in range(  # type: ignore[call-overload]
                2, K_ITERS - 2, UNROLL, init=init_state
            ):
                off = 0
                a0f = _unflat_frag(state[off : off + n_a], N_TILES_A)
                off += n_a
                b0f = _unflat_frag(state[off : off + n_b], N_TILES_B)
                off += n_b
                b1f = _unflat_frag(state[off : off + n_b], N_TILES_B)
                off += n_b
                sc = _unflat_sc(state[off : off + n_sc])
                off += n_sc
                c00f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c01f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c10f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c11f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                accs = (c00f, c01f, c10f, c11f)

                bufs = bufs0
                for u in range_constexpr(UNROLL):
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        kk + u, u % 2, a0f, b0f, b1f, sc, accs, bufs
                    )

                new_state = (
                    _flat_frag(a0f)
                    + _flat_frag(b0f)
                    + _flat_frag(b1f)
                    + _flat_sc(sc)
                    + [_R(x) for x in accs[0]]
                    + [_R(x) for x in accs[1]]
                    + [_R(x) for x in accs[2]]
                    + [_R(x) for x in accs[3]]
                )
                state = yield new_state

            off = 0
            a0_frag = _unflat_frag(state[off : off + n_a], N_TILES_A)
            off += n_a
            b0_frag = _unflat_frag(state[off : off + n_b], N_TILES_B)
            off += n_b
            b1_frag = _unflat_frag(state[off : off + n_b], N_TILES_B)
            off += n_b
            sc = _unflat_sc(state[off : off + n_sc])
            off += n_sc
            c00_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c01_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c10_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11_frag = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS

            # Tail step K_ITERS - 2 (no gather; reads the last scale block)
            saR0, saR1, sbC = sc
            _scn = [None, None, None, None]  # type: list
            _rd_scn = _read_scale_thunks(fx.Int32(K_ITERS - 1), _scn)
            _a1 = [None] * N_TILES_A
            wait_barrier((2 * N_TILES_A) + (2 * N_TILES_B))
            # claim the next tile now (thread 0; younger than every load the
            # remaining waits count, so they can only over-wait on it)
            nxt = _buffer_atomic_add(tm_rsrc, claim_off, 1)
            il = _s2r_thunks(a_s2r, a_cur1, _a1, N_TILES_A, False) + _rd_scn
            c00_frag = mfma.call(
                a0_frag, b0_frag, c00_frag, saR0, sbC, 0, 0, interleave=il
            )
            a1_frag = _a1
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, saR0, sbC, 1, 0)
            _a0n = [None] * N_TILES_A
            _b0n = [None] * N_TILES_B
            _b1n = [None] * N_TILES_B
            wait_barrier(1 * N_TILES_A)
            il = (
                _s2r_thunks(a_s2r, a_next0, _a0n, N_TILES_A, False)
                + _s2r_thunks(b_s2r, b_next0, _b0n, N_TILES_B, True)
                + _s2r_thunks(b_s2r, b_next1, _b1n, N_TILES_B, True)
            )
            c10_frag = mfma.call(
                a1_frag, b0_frag, c10_frag, saR1, sbC, 0, 0, interleave=il
            )
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, saR1, sbC, 1, 0)
            a0_frag = _a0n
            b0_frag = _b0n
            b1_frag = _b1n

            # Tail step K_ITERS - 1 (its A half 1 sits in a_next1)
            _a1 = [None] * N_TILES_A
            wait_barrier(0)
            if tid == 0:
                _publish(1, nxt)
            saR0, saR1, sbC = (_scn[0], _scn[1], _scn[2] + _scn[3])
            il = _s2r_thunks(a_s2r, a_next1, _a1, N_TILES_A, False)
            c00_frag = mfma.call(
                a0_frag, b0_frag, c00_frag, saR0, sbC, 0, 1, interleave=il
            )
            a1_frag = _a1
            c01_frag = mfma.call(a0_frag, b1_frag, c01_frag, saR0, sbC, 1, 1)
            c00_frag = mfma.hold(c00_frag)
            c10_frag = mfma.call(a1_frag, b0_frag, c10_frag, saR1, sbC, 0, 1)
            c01_frag = mfma.hold(c01_frag)
            c11_frag = mfma.call(a1_frag, b1_frag, c11_frag, saR1, sbC, 1, 1)
            c10_frag = mfma.hold(c10_frag)
            c11_frag = mfma.hold(c11_frag, wait=_MFMA_RESULT_WAIT)

            # every wave is done with the tile's LDS; the claim is visible
            wait_barrier(0)
            entry_n = _entry_of(
                fx.Int32(
                    _rocdl.readfirstlane(
                        _T.i32, fx.as_ir_value(fx.Int32(claim_slot[1]))
                    )
                )
            )
            expert_n = _expert_of(entry_n)
            a_offs_n = _a_offsets(entry_n)

            # ---- epilogue: swiglu-OAI + MXFP4 quant, sorted-row output ----
            col_base = tile.tile_j * LDS_BLOCK_N + wave_j * (N_TILES_B * 16)
            colgrp_base = col_base // 32

            def _epilogue(c_gate, c_up, base_row, inter=(), defer=False):
                """One quadrant pair (rows base_row + ti*16 + r16, wave's 64 gate
                cols), row tiles in pairs (2 tp, 2 tp + 1) that share the e8m0
                exchange. ``inter[k]``: thunks run after the k-th (p, ti) block's
                swiglu; ``defer``: return the stores as thunks instead of issuing
                them, and fence each block (the inter thunks carry the next tile's
                prologue loads: unfenced, the scheduler bunches them and they
                stall at issue)."""
                stores = []
                k_it = 0
                for p in range_constexpr(N_TILES_B // 2):  # 32-col group p
                    colgrp = colgrp_base + p
                    sc_in_block = (colgrp % 4) * 64 + r16 * 4 + ((colgrp % 8) // 4) * 2
                    for tp in range_constexpr(N_TILES_A // 2):
                        hs = []
                        amaxs = []
                        for ti in (2 * tp, 2 * tp + 1):
                            gv = Vec(c_gate[mfma.idx(ti, 2 * p)])
                            gw = Vec(c_gate[mfma.idx(ti, 2 * p + 1)])
                            uv = Vec(c_up[mfma.idx(ti, 2 * p)])
                            uw = Vec(c_up[mfma.idx(ti, 2 * p + 1)])
                            h = []
                            for cg, cu in ((gv, uv), (gw, uw)):
                                h += _swiglu_oai_x4(
                                    [fx.Float32(cg[v]) for v in range_constexpr(4)],
                                    [fx.Float32(cu[v]) for v in range_constexpr(4)],
                                )
                            a01 = _fmax3_abs(h[0], h[1], h[2])
                            a34 = _fmax3_abs(h[3], h[4], h[5])
                            a67 = _fmax3_abs(h[6], h[7], a01)
                            amaxs.append(_maxf_nn(a67, a34))
                            hs.append(h)
                            if const_expr(k_it < len(inter)):
                                for th in inter[k_it]:
                                    th()
                            k_it += 1
                            if const_expr(defer):
                                fx.rocdl.sched_barrier(0)
                        e8m0s = _e8m0_pair(amaxs[0], amaxs[1])
                        for k in range_constexpr(2):
                            h = hs[k]
                            scale_f = _as_f32(e8m0s[k] << 23)
                            pa = _cvt_pk_fp4(fx.Int32(0), h[0], h[1], scale_f, 0)
                            pa = _cvt_pk_fp4(pa, h[2], h[3], scale_f, 1)
                            pb = _cvt_pk_fp4(fx.Int32(0), h[4], h[5], scale_f, 0)
                            pb = _cvt_pk_fp4(pb, h[6], h[7], scale_f, 1)
                            # (the old a4w4 gemm1's store: after the swap lane group
                            # g holds tile 2p + g%2, cols (g//2)*8 .. +8 = one dword)
                            pa, pb = _permlane16_swap(pa, pb)
                            row = base_row + (2 * tp + k) * 16 + r16
                            col = col_base + (2 * p + (g % 2)) * 16 + (g // 2) * 8
                            stores.append(
                                functools.partial(
                                    buffer_ops.buffer_store,
                                    pa | (pb << 16),
                                    out_rsrc,
                                    row * (I // 2) + col // 2,
                                    offset_is_bytes=True,
                                )
                            )
                            if const_expr(not defer):
                                stores.pop()()
                        row32 = (base_row // 32) + tp
                        blk = row32 * OUT_SC_BLOCKS_PER_ROW32 + colgrp // 8
                        pair = e8m0s[0] | (e8m0s[1] << 8)
                        pair16 = fx.Int32(pair).to(fx.Int16)
                        stores.append(
                            functools.partial(
                                buffer_ops.buffer_store,
                                pair16,
                                osc_rsrc,
                                blk * 256 + sc_in_block,
                                offset_is_bytes=True,
                            )
                        )
                        if const_expr(not defer):
                            stores.pop()()
                return stores

            row_r0 = tile.m_base + wave_i * (N_TILES_A * 16)
            row_r1 = row_r0 + LDS_BLOCK_M
            # the next tile's prologue (past the run: tile 0 with every load out of
            # range, drained before exit) spread over the first quadrant pair's
            # blocks 1..7 (block 0 covers the sorted-ids latency); its stores
            # wait until those loads are issued (the compiler's wait for the
            # sorted ids would otherwise drain them), then spread over the second
            live_n = entry_n >= 0
            nt = _Tile(
                live_n.select(entry_n, fx.Int32(0)),
                expert_n,
                a_offs_n,
                live=live_n.select(fx.Int32(1), fx.Int32(0)),
            )
            grp = nt.prologue_groups()
            inter0 = [
                [],
                grp[0] + grp[1],
                grp[2],
                grp[3],
                grp[4],
                grp[5],
                grp[6],
                grp[7] + grp[8],
            ]
            stores0 = _epilogue(c00_frag, c01_frag, row_r0, inter=inter0, defer=True)
            n_it = N_TILES_A * (N_TILES_B // 2)
            inter1 = [stores0[k::n_it] for k in range(n_it)]
            _epilogue(c10_frag, c11_frag, row_r1, inter=inter1)

            return entry_n, expert_n, a_offs_n

        while entry >= 0:
            entry, expert, a_offs = _run_tile(entry, expert, a_offs)

        # the last tile's (sanitized) prologue loads land before the LDS goes away
        fx.rocdl.s_waitcnt(vmcnt=0)

    @flyc.jit
    def launch_gemm1_mxfp4_h6144_i3072_persistent(
        A: fx.Tensor,
        W13: fx.Tensor,
        OUT_Q: fx.Tensor,
        A_scale: fx.Tensor,
        W13_scale: fx.Tensor,
        OUT_scale: fx.Tensor,
        sorted_ids: fx.Tensor,
        sorted_expert_ids: fx.Tensor,
        n_tokens: fx.Int32,
        num_m_blocks: fx.Int32,
        a_scale_bytes: fx.Int32,
        tile_map_t: fx.Tensor,
        grid_size: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_gemm1_mxfp4_h6144_i3072_persistent(
            A,
            W13,
            OUT_Q,
            A_scale,
            W13_scale,
            OUT_scale,
            sorted_ids,
            sorted_expert_ids,
            n_tokens,
            num_m_blocks,
            a_scale_bytes,
            tile_map_t,
            grid_size,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": "256,256",
            },
        ).launch(grid=(N_CTAS, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_gemm1_mxfp4_h6144_i3072_persistent


def interleave_w13_scales(w13_scale_shuffled: torch.Tensor) -> torch.Tensor:
    """Aiter's e8m0_shuffle'd W13 scales [E, 2I, H/32] (gate rows, then up rows) ->
    the gate/up-interleaved shuffle gemm1 reads (the MXFP8 chain's layout)."""
    from aiter.ops.shuffle import shuffle_scale

    e, n, k32 = w13_scale_shuffled.shape
    t = w13_scale_shuffled.reshape(e * n // 32, k32 // 8, 4, 16, 2, 2)
    raw = t.permute(0, 5, 3, 1, 4, 2).reshape(e, n, k32)  # row-major again
    return shuffle_scale(
        raw.reshape(e * n, k32), e, is_guinterleave=True, gate_up=True
    ).view(torch.uint8)
