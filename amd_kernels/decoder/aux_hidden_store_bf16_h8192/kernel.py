# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""fp32 residual rows -> bf16 into a column slice of a wider row-strided buffer.

``rows_per_wg`` rows per workgroup of 256 threads; thread t owns columns [8 (t + 256 p), +8) for p in 0..3 of each
row (two 16 B loads, one 16 B store per pack). All loads of a workgroup are issued before its stores.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

H = 8192
THREADS = 256
PACKS = H // (8 * THREADS)


def _pk_bf16(a, b):
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


@functools.cache
def compile_aux_hidden_store(rows_per_wg: int, cm: int = 0):
    name = f"aux_hidden_store_bf16_h8192_r{rows_per_wg}_c{cm}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(arg_src: fx.Int64, arg_dst: fx.Int64, i32_m: fx.Int32, i32_ld: fx.Int32):
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        off = [(tx + THREADS * p) * 8 for p in range(PACKS)]
        xs = []
        for j in range_constexpr(rows_per_wg):
            row = bx * rows_per_wg + j
            ok = row < i32_m
            src = buffer_ops.create_buffer_resource_from_addr(arg_src + fx.Int64(row) * (H * 4),
                                                              num_records_bytes=H * 4)
            x = []
            for p in range_constexpr(PACKS):
                lo = Vec(buffer_ops.buffer_load(src, off[p], vec_width=4, dtype=fx.Float32, mask=ok, cache_modifier=cm))
                hi = Vec(buffer_ops.buffer_load(src, off[p] + 4, vec_width=4, dtype=fx.Float32, mask=ok, cache_modifier=cm))
                x.append([fx.Float32(lo[k]) for k in range(4)] + [fx.Float32(hi[k]) for k in range(4)])
            xs.append(x)
        for j in range_constexpr(rows_per_wg):
            row = bx * rows_per_wg + j
            ok = row < i32_m
            dst = buffer_ops.create_buffer_resource_from_addr(arg_dst + fx.Int64(row) * fx.Int64(i32_ld) * 2,
                                                              num_records_bytes=H * 2)
            for p in range_constexpr(PACKS):
                v = xs[j][p]
                buffer_ops.buffer_store(Vec.from_elements([_pk_bf16(v[2 * i], v[2 * i + 1]) for i in range_constexpr(4)],
                                                          fx.Int32), dst, off[p] // 2, mask=ok, cache_modifier=cm)

    @flyc.jit
    def launch(i32_m: fx.Int32, arg_src: fx.Int64, arg_dst: fx.Int64, i32_ld: fx.Int32, stream: fx.Stream):
        kernel(arg_src, arg_dst, i32_m, i32_ld).launch(
            grid=(fx.Int64((i32_m + rows_per_wg - 1) // rows_per_wg), 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
