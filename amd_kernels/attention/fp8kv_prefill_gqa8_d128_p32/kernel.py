# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/flash_attn_fp8_gfx950.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Causal prefill attention over a paged e4m3 KV cache (gfx950, FP8 x FP8 MFMA), one launch for prefix + new block.

The dual-wave software pipeline (8 waves, 256 query rows of one head per workgroup, two 64-key tiles per iteration
through a 6-deep LDS ring, lazy online-softmax rescale, split-K with a combine kernel) is adapted from AITER's gfx950
FlyDSL fp8 flash attention. Changed here: K/V come straight from the paged cache (per-page buffer descriptors built on
the scalar unit, sized to the sequence end so rows past it read zeros; page ids through constant-space s_loads one
iteration ahead), queries sit bottom-right of their sequence's KV (prefix + causal new block), and the softmax row sum
is an extra PV MFMA with an all-ones operand instead of VALU adds (the loop is VALU-bound).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from .op_combine import (
    DualwaveSplitKCombineContext,
    DualwaveSplitKCombineHelper,
)
from .op_epilog import DualwaveFp8StoreHelper
from .op_gemm import DualwaveFp8GemmHelper
from .op_lds import (
    DualwaveFp8KvGmemToLdsLoader,
    DualwaveFp8KvLdsToVgprLoader,
    DualwaveFp8QLoader,
)
from .op_softmax import DualwaveFp8SoftmaxHelper
from .pipeline import (
    DualwaveFp8KernelContext,
    _make_dualwave_swp_fp8_traits,
    _s_setprio,
    _stagger_extra_barrier_if_one,
    _waitcnt_vm_n,
    dualwave_fp8_dma_per_iter,
)


def build_flash_attn_dualwave_swp_fp8_module(
    num_heads,
    head_dim,
    head_dim_v=None,
    causal=True,
    num_kv_heads=None,
    daz=True,
    dualwave_swp_lazy_rescale=True,
    rescale_threshold=6.0,
    dualwave_swp_setprio=True,
    dualwave_swp_enable_stagger=True,
    num_kv_splits=1,
    block_m=256,
    return_lse=False,
    rowsum_mfma=True,
):
    """Build the gfx950 dual-wave fp8 launcher (dense, packed varlen, or split-K)."""
    gpu_arch = get_hip_arch()

    if not gpu_arch.startswith("gfx950"):
        raise RuntimeError(
            f"flash_attn_dualwave_swp requires gfx950+ (uses ds_read_tr16_b64), got {gpu_arch}"
        )
    if head_dim_v is None:
        head_dim_v = head_dim

    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert num_heads % num_kv_heads == 0
    NUM_KV_SPLITS = int(num_kv_splits)
    assert NUM_KV_SPLITS >= 1

    # All compile-time tile/layout constants live in the fp8 traits object.
    traits = _make_dualwave_swp_fp8_traits(
        num_heads,
        num_kv_heads,
        head_dim,
        head_dim_v=head_dim_v,
        block_m=block_m,
        causal=causal,
        daz=daz,
        dualwave_swp_lazy_rescale=dualwave_swp_lazy_rescale,
        rescale_threshold=rescale_threshold,
        dualwave_swp_setprio=dualwave_swp_setprio,
        dualwave_swp_enable_stagger=dualwave_swp_enable_stagger,
        num_kv_splits=num_kv_splits,
        varlen=True,
        cross_seqlen=True,
        return_lse=return_lse,
    )
    # Builder-level aliases used by SharedStorage and the launch/compile wrappers.
    SPLITK = traits.SPLITK
    BLOCK_M = traits.BLOCK_M
    BLOCK_SIZE = traits.BLOCK_SIZE
    HEAD_DIM = traits.HEAD_DIM
    NUM_HEADS_Q = traits.NUM_HEADS_Q
    BATCH_INTERLEAVE_GROUP = traits.BATCH_INTERLEAVE_GROUP
    RETURN_LSE = traits.RETURN_LSE
    DEFAULT_STRIDE_Q_N = traits.DEFAULT_STRIDE_Q_N
    DEFAULT_STRIDE_O_N = traits.DEFAULT_STRIDE_O_N
    _lds_elem_dtype = fx.Float8E4M3FN

    # fx.Array rejects a length of 0.
    _q_lds_elems = BLOCK_M * HEAD_DIM if traits.QLDS else 16

    @fx.struct
    class SharedStorage:
        kv: fx.Array[_lds_elem_dtype, traits.LDS_KV_TOTAL_SIZE, 16]
        vt: fx.Array[fx.BFloat16, traits.VT_BF16_TOTAL, 16]
        q: fx.Array[_lds_elem_dtype, _q_lds_elems, 16]

    # BN128: two BLOCK_N=64 KV tiles per iteration, one merged softmax correction.
    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fp8kv_paged_prefill_kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveFp8KernelContext(
            traits,
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_lds(SharedStorage)
        ctx.init_thread_mapping()
        if const_expr(traits.CAUSAL):
            ctx.init_causal_lpt_order()
        ctx.init_sequence_lengths()
        ctx.init_descriptors()
        ctx.init_atoms_and_lds_ptrs()
        ctx.init_dma_thread_offsets()
        ctx.init_descale()
        ctx.init_tile_bounds()
        ctx.init_workspace_io()

        q_loader = DualwaveFp8QLoader(ctx)
        gemm_helper = DualwaveFp8GemmHelper(ctx)
        softmax_helper = DualwaveFp8SoftmaxHelper(ctx)
        kv_gmem_to_lds = DualwaveFp8KvGmemToLdsLoader(ctx)
        kv_lds_to_regs = DualwaveFp8KvLdsToVgprLoader(ctx)
        output_store = DualwaveFp8StoreHelper(ctx)

        BN = traits.BLOCK_N
        D_CHUNKS = traits.D_CHUNKS
        NPF = const_expr(traits.NUM_PREFETCH_K)
        NPF_I = const_expr(fx.Index(NPF))
        t0 = ctx.split_t0
        t_end = ctx.split_t_end

        def _pp_prio(v):
            if const_expr(traits.DUALWAVE_SWP_SETPRIO):
                _s_setprio(v)

        DMA_PER_ITER = const_expr(dualwave_fp8_dma_per_iter(traits))

        def _phase_bar():
            _waitcnt_vm_n(DMA_PER_ITER)
            rocdl.sched_barrier(0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)

        # The row sum rides the PV MFMA: an all-ones (e4m3 1.0) A operand sums the e4m3 P
        # columns into a 17th accumulator, which takes VALU adds and lane swaps off the
        # softmax (the VALU-bound phase).
        ones = fx.full(8, 0x38383838, fx.Int32)

        def _softmax_part(v_s, l_row, m_new):
            v_s = softmax_helper.sub_m(v_s, m_new)
            v_p = softmax_helper.exp2(v_s, 0)
            v_p = softmax_helper.exp2(v_p, 16)
            if const_expr(not rowsum_mfma):
                l_row = softmax_helper.reduce_sum(l_row, v_p)
            v_p = gemm_helper.cast_p_fp8_direct(v_p)
            return v_p, l_row

        def _pv_part(v_p, v_v, v_o, l_row):
            v_o = gemm_helper.pv(v_p, v_v, v_o)
            if const_expr(rowsum_mfma):
                l_row = gemm_helper._mfma_acc_fp8_wide(_raw(Vec(ones)), v_p, l_row)
            return softmax_helper.anchor_v_o(v_o), l_row

        def _mask_sub(v_s, tile_idx):
            if const_expr(traits.CAUSAL):
                return v_s
            return softmax_helper.seq_pad_mask_if_needed(v_s, tile_idx)

        def _mask_pair(v_s_a, v_s_b, j):
            if const_expr(traits.CAUSAL):
                return softmax_helper.causal_mask_pair_if_needed(v_s_a, v_s_b, j)
            return v_s_a, v_s_b

        def _correct_o(v_o, m_row, l_row, m_tile):
            if const_expr(rowsum_mfma):
                return softmax_helper.lazy_correct_o_vec_l(v_o, m_row, l_row, m_tile)
            if const_expr(traits.DUALWAVE_SWP_LAZY_RESCALE):
                return softmax_helper.lazy_correct_o(v_o, m_row, l_row, m_tile)
            m_new, corr = softmax_helper.rescale_from_tile_max(m_row, m_tile)
            softmax_helper.scale_o(v_o, corr)
            return v_o, m_new, softmax_helper.apply_l_rescale(l_row, corr)

        def _merge_tile_max(v_s_a, v_s_b):
            m_tile = softmax_helper.max2(
                softmax_helper.reduce_max(v_s_a), softmax_helper.reduce_max(v_s_b)
            )
            m_tile = softmax_helper.floor_masked_max(m_tile)
            return m_tile

        def _load_q_regs():
            ctx.init_q_row()
            return ctx.q_row, gemm_helper.load_q_wide()

        assert traits.QLDS
        PPT = BN // traits.PAGE_SIZE
        pg01 = ctx.load_pages4(fx.Int32(t0) * PPT)
        pg23 = ctx.load_pages4(fx.Int32(t0) * PPT + 4)
        pg_next = ctx.load_pages4(fx.Int32(t0) * PPT + 8)

        kv_gmem_to_lds.load_k(t0 * BN, t0 % NPF_I, pg01[0:2])
        q_loader.stage_q_to_lds()
        rocdl.s_waitcnt(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        q_row, q_wide = _load_q_regs()

        kv_gmem_to_lds.load_k((t0 + 1) * BN, (t0 + 1) % NPF_I, pg01[2:4])
        kv_gmem_to_lds.load_v(t0 * BN, t0 % NPF_I, pg01[0:2])
        kv_gmem_to_lds.load_v((t0 + 1) * BN, (t0 + 1) % NPF_I, pg01[2:4])
        kv_gmem_to_lds.load_k((t0 + 2) * BN, (t0 + 2) % NPF_I, pg23[0:2])
        kv_gmem_to_lds.load_k((t0 + 3) * BN, (t0 + 3) % NPF_I, pg23[2:4])
        kv_gmem_to_lds.load_v((t0 + 2) * BN, (t0 + 2) % NPF_I, pg23[0:2])
        kv_gmem_to_lds.load_v((t0 + 3) * BN, (t0 + 3) % NPF_I, pg23[2:4])
        rocdl.s_waitcnt(0)
        rocdl.sched_barrier(0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)

        if const_expr(traits.DUALWAVE_SWP_ENABLE_STAGGER):
            _stagger_extra_barrier_if_one(ctx.stagger_i32)
        _pp_prio(1)

        # Seed the running max at the same floor `floor_masked_max` clamps every
        # tile max to, not -inf: max(floor, m_tile) == max(-inf, m_tile) for any
        # tile the kernel can produce, but the kernel compiles with fast fp math
        # (nnan+ninf), under which a *compile-time* -inf reaching an arithmetic op
        # is poison. A q-block whose causal window is empty skips the tile loop
        # entirely and carries this seed straight into `m_row * c_logit_scale` in
        # the epilogue, so with -inf that multiply yields a garbage register and
        # the fully-masked row's LSE comes out NaN instead of -inf.
        m_row = ctx.c_neg_floor
        l_row = ctx.c_zero_v16f32 if const_expr(rowsum_mfma) else ctx.c_zero_f
        v_o = [ctx.c_zero_v16f32 for _ in range_constexpr(D_CHUNKS)]

        def _ring_wrap(x):
            x = fx.Int32(x)
            return fx.Index((x >= fx.Int32(NPF)).select(x - fx.Int32(NPF), x))

        init_args = [m_row, l_row] + v_o + [t0 % NPF_I] + pg_next
        loop_results = init_args
        for j, loop_args in range(fx.Index(t0), t_end, 2, init=init_args):
            m_row = loop_args[0]
            l_row = loop_args[1]
            v_o = [loop_args[2 + i] for i in range_constexpr(D_CHUNKS)]

            a_buf = loop_args[2 + D_CHUNKS]
            pg = [loop_args[3 + D_CHUNKS + i] for i in range_constexpr(4)]
            pg_next = ctx.load_pages4(fx.Int32(j) * PPT + 12)
            b_buf = _ring_wrap(a_buf + 1)
            nn_a_buf = _ring_wrap(a_buf + 2)
            f_a_buf = _ring_wrap(a_buf + 4)
            f_b_buf = _ring_wrap(a_buf + 5)

            v_k_a = kv_lds_to_regs.load_k(a_buf)
            v_k_b = kv_lds_to_regs.load_k(b_buf)

            v_s_a = gemm_helper.qk(v_k_a, q_wide)
            v_s_b = gemm_helper.qk(v_k_b, q_wide)
            v_v_a = kv_lds_to_regs.load_v(a_buf)

            kv_gmem_to_lds.load_k((j + 4) * BN, f_a_buf, pg[0:2])
            kv_gmem_to_lds.load_k((j + 5) * BN, f_b_buf, pg[2:4])
            kv_gmem_to_lds.load_v((j + 4) * BN, f_a_buf, pg[0:2])
            kv_gmem_to_lds.load_v((j + 5) * BN, f_b_buf, pg[2:4])

            _phase_bar()
            _pp_prio(0)
            v_s_a = _mask_sub(v_s_a, j)
            v_s_b = _mask_sub(v_s_b, j + 1)
            v_s_a, v_s_b = _mask_pair(v_s_a, v_s_b, j)
            m_tile = _merge_tile_max(v_s_a, v_s_b)
            v_o, m_new, l_row = _correct_o(v_o, m_row, l_row, m_tile)
            v_o = softmax_helper.anchor_v_o(v_o)
            v_p_a, l_row = _softmax_part(v_s_a, l_row, m_new)
            _phase_bar()
            _pp_prio(1)
            v_v_b = kv_lds_to_regs.load_v(b_buf)
            v_o, l_row = _pv_part(v_p_a, v_v_a, v_o, l_row)
            _phase_bar()
            _pp_prio(0)
            v_p_b, l_row = _softmax_part(v_s_b, l_row, m_new)
            m_row = m_new

            _pp_prio(1)
            v_o, l_row = _pv_part(v_p_b, v_v_b, v_o, l_row)
            _phase_bar()
            loop_results = yield [m_row, l_row] + v_o + [nn_a_buf] + pg_next
        m_row = loop_results[0]
        l_row = loop_results[1]
        v_o = [loop_results[2 + i] for i in range_constexpr(D_CHUNKS)]
        if const_expr(rowsum_mfma):
            l_row = Vec(l_row)[0]

        inv_l_rcp = rocdl.rcp(T.f32, _raw(l_row))
        inv_l = fx.Float32(
            (fx.Float32(l_row) > ctx.c_zero_f).select(inv_l_rcp, ctx.c_zero_f)
        )
        inv_l = inv_l * ctx.vd_fp8
        softmax_helper.scale_o(v_o, inv_l)
        rocdl.s_barrier()
        if const_expr(not SPLITK):
            output_store.store_final_o(v_o, q_row, m_row, l_row)
        else:
            output_store.store_splitk_partial_o(v_o, m_row, l_row, q_row)
            output_store.store_empty_split()

    # Combine kernel: out = sum_s w_s * O_s / sum_s w_s * l_s, w_s = exp2(m_s - m_max).
    # One wave row of 32 lanes covers a (b, h, s) row, 4 contiguous cols/lane.
    COMBINE_BLOCK = 256
    COMBINE_LANES_PER_ROW = traits.HEAD_DIM_V // 4
    COMBINE_ROWS_PER_BLOCK = COMBINE_BLOCK // COMBINE_LANES_PER_ROW

    @flyc.kernel(known_block_size=[COMBINE_BLOCK, 1, 1])
    def flash_attn_splitk_combine_kernel(
        O: fx.Tensor,
        WS: fx.Tensor,
        CuSeqQ: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        stride_o_n: fx.Int32,
        lse_stride_h: fx.Int32,
    ):
        ctx = DualwaveSplitKCombineContext(
            traits,
            O,
            WS,
            batch_size,
            seq_len,
            stride_o_n,
            CuSeqQ=CuSeqQ,
            LSE=LSE,
            lse_stride_h=lse_stride_h,
        )
        ctx.init_types_and_constants()
        ctx.init_runtime_indices()
        ctx.init_thread_mapping(COMBINE_ROWS_PER_BLOCK, COMBINE_LANES_PER_ROW)
        ctx.init_workspace()
        ctx.init_descriptors()

        combine = DualwaveSplitKCombineHelper(ctx)
        m_s, l_s = combine.load_ml_rows()
        m_max = combine.reduce_m_max(m_s)
        acc, den = combine.accumulate_splits(m_s, l_s, m_max)
        if const_expr(RETURN_LSE):
            combine.store_lse(m_max, den)
        o_pack = combine.pack_output(acc, den)
        combine.store_output(o_pack)

    @flyc.jit
    def launch_fp8kv_paged_prefill(
        Q: fx.Tensor,
        KV: fx.Tensor,
        BlockTable: fx.Tensor,
        O: fx.Tensor,
        Workspace: fx.Tensor,
        CuSeqQ: fx.Tensor,
        SeqLensKv: fx.Tensor,
        QDescale: fx.Tensor,
        KDescale: fx.Tensor,
        VDescale: fx.Tensor,
        LSE: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        bt_stride: fx.Int32,
        stride_q_n: fx.Int32,
        page_stride: fx.Int32,
        softmax_scale: fx.Float32,
        lse_stride_h: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008  framework idiom
    ):
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len)
        num_q_blocks = (sl_idx + BLOCK_M - 1) // BLOCK_M
        if const_expr(SPLITK):
            grid_z = bs_idx * NUM_KV_SPLITS
        elif const_expr(BATCH_INTERLEAVE_GROUP > 1):
            grid_z = bs_idx // BATCH_INTERLEAVE_GROUP
        else:
            grid_z = bs_idx

        passthrough_entries = (
            [
                ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        fp8kv_paged_prefill_kernel(
            Q,
            KV,
            BlockTable,
            O,
            Workspace,
            CuSeqQ,
            SeqLensKv,
            QDescale,
            KDescale,
            VDescale,
            LSE,
            seq_len,
            bt_stride,
            stride_q_n,
            page_stride,
            softmax_scale,
            lse_stride_h,
            value_attrs={
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{BLOCK_SIZE},{BLOCK_SIZE}",
                "passthrough": passthrough_entries,
            },
        ).launch(
            grid=(NUM_HEADS_Q * BATCH_INTERLEAVE_GROUP, num_q_blocks, grid_z),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
        )
        if const_expr(SPLITK):
            # One batch per y block keeps the combine kernel's O descriptor wave-uniform.
            combine_rows = NUM_HEADS_Q * sl_idx
            combine_blocks = (
                combine_rows + (COMBINE_ROWS_PER_BLOCK - 1)
            ) // COMBINE_ROWS_PER_BLOCK
            if const_expr(traits.HEAD_DIM_V == HEAD_DIM):
                stride_o_n = stride_q_n
            else:
                stride_o_n = fx.Int32(DEFAULT_STRIDE_O_N)
            flash_attn_splitk_combine_kernel(
                O, Workspace, CuSeqQ, LSE, batch_size, seq_len, stride_o_n, lse_stride_h
            ).launch(
                grid=(combine_blocks, bs_idx, 1),
                block=(COMBINE_BLOCK, 1, 1),
                stream=stream,
            )

    _dualwave_swp_llvm_options = {
        "enable-post-misched": False,
        "lsr-drop-solution": True,
        "disable-machine-sink": True,
    }

    _dualwave_swp_compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": _dualwave_swp_llvm_options,
    }

    def _prepare(
        Q,
        KV,
        BlockTable,
        O,
        batch_size,
        seq_len,
        *,
        cu_seqlens_q,
        seq_lens_kv,
        page_stride,
        softmax_scale,
        q_descale,
        k_descale,
        v_descale,
        workspace=None,
        lse=None,
        lse_stride_h=0,
        stream=None,
    ):
        if SPLITK and workspace is None:
            raise ValueError("num_kv_splits > 1 requires a fp32 workspace")
        if RETURN_LSE and (lse is None or not lse_stride_h):
            raise ValueError("return_lse=True requires a fp32 lse tensor and lse_stride_h")
        return (
            Q,
            KV,
            BlockTable,
            O,
            workspace if SPLITK else O,
            cu_seqlens_q,
            seq_lens_kv,
            q_descale,
            k_descale,
            v_descale,
            O if lse is None else lse,
            batch_size,
            seq_len,
            BlockTable.stride(0),
            DEFAULT_STRIDE_Q_N,
            page_stride,
            softmax_scale,
            lse_stride_h,
            fx.Stream(stream),
        )

    def _launch(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            a = _prepare(*args, **kwargs)
            cf = getattr(launch_fp8kv_paged_prefill, "_cf", None)
            if cf is None:
                launch_fp8kv_paged_prefill._cf = flyc.compile(launch_fp8kv_paged_prefill, *a)
            else:
                cf(*a)

    def _compile(*args, **kwargs):
        with CompilationContext.compile_hints(_dualwave_swp_compile_hints):
            return flyc.compile(
                launch_fp8kv_paged_prefill, *_prepare(*args, **kwargs)
            )

    _launch.compile = _compile

    return _launch
