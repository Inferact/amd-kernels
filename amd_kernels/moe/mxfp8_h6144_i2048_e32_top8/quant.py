# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 activation quant: bf16 [M, H] -> e4m3 codes [M, H] + row-major e8m0 scales [M, H/32]."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common.launch import _run_compiled

H = 6144


def _e8m0(amax):
    u = (amax * fx.Float32(1.0 / 448.0)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [old_v, fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


@functools.cache
def compile_quant():
    @flyc.kernel(name="mxfp8_quant_h6144", known_block_size=[256, 1, 1])
    def kernel(X: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * H * 2)
        qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=m * H)
        sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * (H // 32))
        raw = Vec(buffer_ops.buffer_load(xr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32))
        v = []
        for j in range_constexpr(4):
            dw = fx.Int32(raw[j])
            v.append((dw << 16).bitcast(fx.Float32))
            v.append((dw & fx.Int32(-65536)).bitcast(fx.Float32))
        amax = fx.math.absf(v[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(v[j])
            amax = (amax > z).select(amax, z)
        for sh in range_constexpr(2):
            z = amax.shuffle_xor(1 << sh, 64)
            amax = (amax > z).select(amax, z)
        e = _e8m0(amax)
        scale = (e << 23).bitcast(fx.Float32)
        lo = _fp8(fx.Int32(0), v[0], v[1], scale, False)
        lo = _fp8(lo, v[2], v[3], scale, True)
        hi = _fp8(fx.Int32(0), v[4], v[5], scale, False)
        hi = _fp8(hi, v[6], v[7], scale, True)
        buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), qr, (row * H + col) // 4)
        buffer_ops.buffer_store(e.to(fx.Int8), sr, row * (H // 32) + col // 32, offset_is_bytes=True,
                                mask=(tx % 4) == 0)

    @flyc.jit
    def launch(X: fx.Tensor, Q: fx.Tensor, S: fx.Tensor, m: fx.Int32, stream: fx.Stream):
        kernel(X, Q, S, m).launch(grid=(m * 3, 1, 1), block=(256, 1, 1), stream=stream)
    return launch


def mxfp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == H
    q = torch.empty((m, H), dtype=torch.uint8, device=x.device)
    s = torch.empty((m, H // 32), dtype=torch.uint8, device=x.device)
    if m:
        _run_compiled(compile_quant(), x.view(-1), q.view(-1), s.view(-1), m, torch.cuda.current_stream())
    return q, s


PACK_BYTES = 6400  # 6144 (e4m3) + 192 (e8m0) + 32 (8*fp32 weights) + 32 (8*int32 ids)


@functools.cache
def compile_quant_and_pack():
    @flyc.kernel(name="mxfp8_quant_pack_h6144_top8", known_block_size=[256, 1, 1])
    def kernel(X: fx.Tensor, W: fx.Tensor, ID: fx.Tensor, P: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * H * 2)
        wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=m * 32)
        idr = buffer_ops.create_buffer_resource(ID, max_size=False, num_records_bytes=m * 32)
        pr = buffer_ops.create_buffer_resource(P, max_size=False, num_records_bytes=m * PACK_BYTES)
        raw = Vec(buffer_ops.buffer_load(xr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32))
        v = []
        for j in range_constexpr(4):
            dw = fx.Int32(raw[j])
            v.append((dw << 16).bitcast(fx.Float32))
            v.append((dw & fx.Int32(-65536)).bitcast(fx.Float32))
        amax = fx.math.absf(v[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(v[j])
            amax = (amax > z).select(amax, z)
        for sh in range_constexpr(2):
            z = amax.shuffle_xor(1 << sh, 64)
            amax = (amax > z).select(amax, z)
        e = _e8m0(amax)
        scale = (e << 23).bitcast(fx.Float32)
        lo = _fp8(fx.Int32(0), v[0], v[1], scale, False)
        lo = _fp8(lo, v[2], v[3], scale, True)
        hi = _fp8(fx.Int32(0), v[4], v[5], scale, False)
        hi = _fp8(hi, v[6], v[7], scale, True)
        row_b = row * PACK_BYTES
        buffer_ops.buffer_store(Vec.from_elements([lo, hi], fx.Int32), pr, (row_b + col) // 4)
        buffer_ops.buffer_store(
            e.to(fx.Int8), pr, row_b + H + col // 32, offset_is_bytes=True, mask=(tx % 4) == 0
        )
        is_meta = (chunk == 0) & (tx < 8)
        wv = buffer_ops.buffer_load(wr, row * 8 + tx, vec_width=1, dtype=fx.Int32, mask=is_meta)
        idv = buffer_ops.buffer_load(idr, row * 8 + tx, vec_width=1, dtype=fx.Int32, mask=is_meta)
        buffer_ops.buffer_store(wv, pr, (row_b + 6336) // 4 + tx, mask=is_meta)
        buffer_ops.buffer_store(idv, pr, (row_b + 6368) // 4 + tx, mask=is_meta)

    @flyc.jit
    def launch(X: fx.Tensor, W: fx.Tensor, ID: fx.Tensor, P: fx.Tensor, m: fx.Int32, stream: fx.Stream):
        kernel(X, W, ID, P, m).launch(grid=(m * 3, 1, 1), block=(256, 1, 1), stream=stream)
    return launch


def mxfp8_quant_and_pack(
    x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
) -> torch.Tensor:
    """Fused MXFP8 quant + pack of (xq[6144], xs[192], wt[32], ids[32]) -> [M, 6400] uint8."""
    m = x.shape[0]
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == H
    assert topk_weights.shape == (m, 8) and topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()
    assert topk_ids.shape == (m, 8) and topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    p = torch.empty((m, PACK_BYTES), dtype=torch.uint8, device=x.device)
    if m:
        _run_compiled(
            compile_quant_and_pack(),
            x.view(-1),
            topk_weights.view(torch.int32).view(-1),
            topk_ids.view(-1),
            p.view(-1),
            m,
            torch.cuda.current_stream(),
        )
    return p
