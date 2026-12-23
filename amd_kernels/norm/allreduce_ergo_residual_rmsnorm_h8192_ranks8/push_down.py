# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py at 42154d8ee0 (v0.1.31.post1):
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The shared expert's down GEMM, bf16 [M, 1024] x bf16 [8192, 1024]^T, whose tiles go straight to the ranks that own
their columns: phase 1 of the ``pushed`` boundary (``kernel.py``) ahead of its call.

The GEMM (an LDS-DMA ring of ``stages`` K tiles, one workgroup a block_m x block_n tile, the sums rounded to bf16 in
LDS) is adapted from ``gemm_a16w16_gfx950_kernel`` in ROCm/aiter and uses its load helpers. The epilogue stores row
``r`` into the packets a two-input boundary would have sent for it: slot ``r % G``, at the parity of that slot's next
use (``G``: ``kernel.grid_for(m, pushed=True)``).

This launch waits for nobody. It runs beside the routed experts. With their w2 in the row layout, one of their
workgroups leaves a compute unit at most 97280 bytes of LDS; every tile here takes more, so it starts where the experts
are done and does not displace them. On the shuffled layout most of their decode workgroups take 24576 bytes or less,
and LDS then holds no tile back.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as G
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950_utils import BlockSwizzle
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .kernel import BUF_BYTES, MAX_SLOTS, _sendable, packet_offset
from .norm_math import SYS, H, load_ptrs, sel

WORLD = 8
SLICE = H // WORLD
# rows up to -> (block_m, block_n, block_k, stages, m_waves, n_waves)
TILES = ((64, (64, 32, 64, 8, 2, 2)), (128, (64, 64, 64, 6, 2, 4)), (512, (128, 64, 64, 5, 4, 2)))


def tile_for(m: int) -> tuple:
    return next(tile for rows, tile in TILES if m <= rows)


@functools.cache
@launcher
def compile_push_down(*, tile):
    name = "shared_push_bf16_t{}x{}x{}x{}_w{}x{}".format(*tile)
    bm, bn, bk, st, mw, nw = tile
    spec = G.make_gemm_a16w16_gfx950_param(
        G.GEMM_A16W16_DTYPE_BF16, G.GEMM_A16W16_DTYPE_BF16, block_m=bm, block_n=bn, block_k=bk, stages=st, split_k=1,
        m_waves=mw, n_waves=nw, k_waves=1, a_is_transposed=False, b_is_transposed=True)
    dt = fx.BFloat16

    @flyc.kernel(name=name, known_block_size=[mw * nw * 64, 1, 1])
    def kernel(a: fx.Tensor, b: fx.Tensor, bufs: fx.Int64, counts: fx.Int64, m: fx.Int32, n: fx.Int32, k: fx.Int32,
               grid: fx.Int32, me: fx.Int32, a_stride: fx.Int32, b_stride: fx.Int32, tiled_mma: fx.TiledMma,
               param: G.GemmA16W16Gfx950Param):
        block_m, block_n, block_k, stages = param.block_m, param.block_n, param.block_k, param.stages
        tid = fx.thread_idx.x
        swizzle = BlockSwizzle(NUM_XCDS=8, NUM_PIDS_THRESHOLD=256, GROUP_M=param.group_m)
        bid_m, bid_n = swizzle.swizzle((m + block_m - 1) // block_m, n // block_n, fx.block_idx.x)
        m0, n0 = bid_m * block_m, bid_n * block_n

        @fx.struct
        class Ring:
            a: fx.Array[dt, stages * block_m * block_k, 16]
            b: fx.Array[dt, stages * block_n * block_k, 16]

        @fx.union
        class Shared:
            ring: Ring
            c: fx.Array[dt, block_m * block_n, 16]

        smem = fx.SharedAllocator().allocate(Shared)
        lds_a, lds_b, lds_c = smem.ring.a.peek().ptr, smem.ring.b.peek().ptr, smem.c.peek().ptr
        ctx = G.make_gemm_ab_load_context(dt, load_tid=tid, ks_begin=fx.Int32(0), param=param)
        mma = tiled_mma.thr_slice(tid)
        copy_a = fx.make_tiled_copy_A(ctx.a_tiled_copy_atom, tiled_mma).get_slice(tid)
        copy_b = fx.make_tiled_copy_B(ctx.b_tiled_copy_atom, tiled_mma).get_slice(tid)
        layout_a, layout_b = G.make_gemm_ab_lds_layouts(block_m, block_n, block_k, False, True, False)
        view_c = fx.make_view(lds_c, fx.make_layout((block_m, block_n), (block_n, 1)))
        frag_a = mma.make_fragment_A(fx.make_view(lds_a, layout_a))
        frag_b = mma.make_fragment_B(fx.make_view(lds_b, layout_b))
        frag_c = mma.make_fragment_C(view_c)
        regs_a, regs_b = copy_a.retile(frag_a), copy_b.retile(frag_b)
        rows = mma.partition_C(fx.make_view(0, fx.make_layout((block_m, block_n), (1, 0))))
        cols = mma.partition_C(fx.make_view(0, fx.make_layout((block_m, block_n), (0, 1))))
        frag_c.fill(0.0)

        def load(k_tile, stage):
            for lds, src, layout, size, bound, off, stride, iters in (
                    (lds_b, b, layout_b, block_n, n, n0, b_stride, param.ldg_b_iters),
                    (lds_a, a, layout_a, block_m, m, m0, a_stride, param.ldg_a_iters)):
                G.async_load_to_lds(
                    tile=G.AsyncLoadTile(
                        lds_base=lds + stage * size * block_k,
                        src_base=fx.get_iter(fx.rocdl.make_buffer_tensor(src, max_size=True)), lds_layout=layout,
                        outer_tile_size=size, outer_bound=bound, global_outer_offset=off, leading_stride=stride,
                        k_tile=k_tile),
                    context=ctx, load_iters=iters, is_k_major=False)

        def compute(stage):
            src_a = copy_a.partition_S(fx.make_view(lds_a + stage * block_m * block_k, layout_a))
            src_b = copy_b.partition_S(fx.make_view(lds_b + stage * block_n * block_k, layout_b))
            for i in range_constexpr(block_k // param.mma_k):
                fx.copy(ctx.b_s2r_copy_atom, src_b[None, None, i], regs_b[None, None, i])
                fx.copy(ctx.a_s2r_copy_atom, src_a[None, None, i], regs_a[None, None, i])
                fx.gemm(tiled_mma, frag_c, frag_a[None, None, i], frag_b[None, None, i], frag_c,
                        traversal_order=fx.GemmTraversalOrder.KNM)

        for stage in range_constexpr(stages - 1):
            load(stage, stage)
            rocdl.asyncmark()
        rocdl.sched_barrier(0)
        steady = k // block_k - (stages - 1)
        for k_tile in range(0, steady, 1):
            rocdl.wait_asyncmark(stages - 2)
            rocdl.s_barrier()
            load(k_tile + (stages - 1), (k_tile + stages - 1) % stages)
            rocdl.asyncmark()
            compute(k_tile % stages)
            rocdl.sched_barrier(0)
        for i in range_constexpr(stages - 1):
            rocdl.wait_asyncmark(stages - 2 - i)
            rocdl.s_barrier()
            compute((steady + i) % stages)

        out = fx.make_fragment_like(frag_c, dt)
        out.store(frag_c.load().to(dt))
        gpu.barrier()
        for i in range_constexpr(fx.size(out.shape).unpack()):
            view_c[fx.get_scalar(rows[i]), fx.get_scalar(cols[i])] = out[i]
        gpu.barrier()

        # eight columns a lane, neighbouring lanes hold neighbouring columns: a store fills whole 64-byte lines
        owner = fx.Int32(rocdl.readfirstlane(T.i32, fx.as_ir_value(fx.Int32(n0 // SLICE))))
        peer = buffer_ops.create_buffer_resource_from_addr(sel(owner, load_ptrs(bufs, WORLD)),
                                                           num_records_bytes=BUF_BYTES)
        uses = buffer_ops.create_buffer_resource_from_addr(counts, num_records_bytes=MAX_SLOTS * 4)
        vecs = block_m * block_n // 8
        for i in range_constexpr((vecs + param.block_threads - 1) // param.block_threads):
            v = param.block_threads * i + tid
            row, col = v // (block_n // 8), v % (block_n // 8) * 8
            if (v < vecs) & (m0 + row < m):
                slot, use = (m0 + row) % grid, (m0 + row) // grid
                par = (fx.Int32(buffer_ops.buffer_load(uses, slot, vec_width=1, dtype=fx.Int32)) + use) & 1
                pack = fx.ptr_load(lds_c + row * block_n + col, result_type=fx.Vector.make_type(8, dt))
                buffer_ops.buffer_store(_sendable(pack.bitcast(fx.Int32)), peer,
                                        (packet_offset(0, par, slot, WORLD, me, 1) + (n0 % SLICE + col) * 2) // 4,
                                        cache_modifier=SYS)

    @flyc.jit
    def launch(a: fx.Tensor, b: fx.Tensor, bufs: fx.Int64, counts: fx.Int64, grid: fx.Int32, me: fx.Int32,
               param: G.GemmA16W16Gfx950Param, stream: fx.Stream):
        m, k = fx.Int32(fx.get_scalar(a.shape[0])), fx.Int32(fx.get_scalar(a.shape[1]))
        n = fx.Int32(fx.get_scalar(b.shape[1]))
        kg = param.mma_k // 4
        tiled_mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.MFMA(param.mma_m, param.mma_n, param.mma_k, dt)),
            fx.make_layout((param.m_waves, param.n_waves, 1), (param.n_waves, 1, 0)),
            fx.make_tile(None, None, fx.make_layout((kg, 4), (1, kg))))
        kernel(a, b, bufs, counts, m, n, k, grid, me, fx.Int32(fx.get_scalar(a.stride[0])),
               fx.Int32(fx.get_scalar(b.stride[1])), tiled_mma, param).launch(
            grid=((m + param.block_m - 1) // param.block_m * (n // param.block_n), 1, 1),
            block=(param.block_threads, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {"llvm_options": dict(G.gemm_a16w16_gfx950.compile_hints["llvm_options"])}
    launch.param = spec
    return launch
