# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One-kernel byte-preserving staging with precomputed layout maps."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.common.tensor_shim import _run_compiled


def load(resource, offset):
    return fx.Int32(buffer_ops.buffer_load(resource, offset, vec_width=1, dtype=fx.Int32))


@functools.cache
def compile_remap():
    @flyc.kernel(known_block_size=[256, 1, 1])
    def kernel(a: fx.Int64, b: fx.Int64, out: fx.Int64,
               sv: fx.Int64, dv: fx.Int64, sw: fx.Int64, dw: fx.Int64,
               split: fx.Int32, nv: fx.Int32, nw: fx.Int32):
        tid = fx.block_idx.x * 256 + fx.thread_idx.x
        dest = buffer_ops.create_buffer_resource_from_addr(out)
        if tid < nv:
            source = buffer_ops.create_buffer_resource_from_addr((tid < split).select(a, b))
            smap = buffer_ops.create_buffer_resource_from_addr(sv)
            dmap = buffer_ops.create_buffer_resource_from_addr(dv)
            src = load(smap, tid)
            dst = load(dmap, tid)
            value = Vec(buffer_ops.buffer_load(source, src * 4, vec_width=4, dtype=fx.Int32))
            buffer_ops.buffer_store(value, dest, dst * 16, offset_is_bytes=True)
        elif tid < nv + nw:
            row = tid - nv
            source = buffer_ops.create_buffer_resource_from_addr(b)
            smap = buffer_ops.create_buffer_resource_from_addr(sw)
            dmap = buffer_ops.create_buffer_resource_from_addr(dw)
            word = fx.Int32(0)
            for byte in range_constexpr(4):
                src = load(smap, row * 4 + byte)
                value = fx.Int32(0)
                if src >= 0:
                    value = (load(source, src // 4) >> ((src % 4) * 8)) & 255
                word = word | (value << (byte * 8))
            buffer_ops.buffer_store(word, dest, load(dmap, row) * 4, offset_is_bytes=True)

    @flyc.jit
    def launch(a: fx.Int64, b: fx.Int64, out: fx.Int64,
               sv: fx.Int64, dv: fx.Int64, sw: fx.Int64, dw: fx.Int64,
               split: fx.Int32, nv: fx.Int32, nw: fx.Int32, stream: fx.Stream):
        kernel(a, b, out, sv, dv, sw, dw, split, nv, nw).launch(
            grid=((nv + nw + 255) // 256, 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def remap(a, b, out, maps, split, stream):
    sv, dv, sw, dw = maps
    _run_compiled(compile_remap(), a.data_ptr(), b.data_ptr(), out.data_ptr(),
                  sv.data_ptr(), dv.data_ptr(), sw.data_ptr(), dw.data_ptr(),
                  split, sv.numel(), dw.numel(), stream)
