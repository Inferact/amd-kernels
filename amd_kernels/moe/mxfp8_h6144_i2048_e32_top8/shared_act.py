# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Standard SwiGLU of a split gate_up row (I = 2048) + MXFP8 quant, one launch (gfx950).

act = bf16(silu(gate) * up) with fp32 math (one bf16 rounding), then MXFP8 with the
served ceil-power-of-two E8M0 scale per 32 columns and E4M3 codes; scales are written
in AITER's shuffled layout for the down GEMM.
"""

import functools
import struct

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common.launch import _run_compiled

I = 2048
NT = I // 8  # one lane per 8 output columns
SCALE_K1 = I // 256
TINY = 0x00800000
HWREG_MODE_FP16_OVFL = 1 | (23 << 6)
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}


def _f32(bits):
    return fx.Int32(bits).bitcast(fx.Float32)


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _maxnum(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _minnum(a, b):
    return fx.Float32(_arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _max_dpp(a, ctrl):
    b = fx.Int32(_rocdl_ops.update_dpp(T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(_bits(a)), ctrl, 0xF, 0xF, True)).bitcast(fx.Float32)
    return _maxnum(a, b)


def _swap_xor1(words):
    return [fx.Int32(_rocdl_ops.update_dpp(T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(w), 0xB1, 0xF, 0xF, True)) for w in words]


def _unpack8(v):
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _pk(a, b):
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


def _bf(vals):
    return _unpack8([_pk(vals[2 * i], vals[2 * i + 1]) for i in range(4)])


def _set_fp16_ovfl():
    _llvm.call_intrinsic(None, "llvm.amdgcn.s.setreg", [fx.Int32(HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()], [], [])


def _cvt_pk_fp8(old, a, b, hi: bool):
    v2i16 = _ir.VectorType.get([2], _ir.IntegerType.get_signless(16))
    res = _llvm.call_intrinsic(
        v2i16, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [_llvm.bitcast(v2i16, fx.as_ir_value(old)), fx.as_ir_value(a), fx.as_ir_value(b),
         fx.as_ir_value(fx.Float32(1.0)), fx.Boolean(hi).ir_value()], [], [],
    )
    return fx.Int32(_llvm.bitcast(T.i32, res))


def _e8m0(y):
    a = fx.math.absf(y[0])
    for v in y[1:]:
        a = _maxnum(a, fx.math.absf(v))
    a = _max_dpp(a, 0x4E)
    a = _maxnum(_max_dpp(a, 0xB1), _f32(TINY))
    d = a / fx.Float32(448.0)
    small = d < _f32(TINY)
    lg = fx.Float32(_rocdl_ops.log(T.f32, fx.as_ir_value(small.select(d * fx.Float32(2.0**32), d)))) - small.select(fx.Float32(32.0), fx.Float32(0.0))
    sb = _minnum(_maxnum(fx.math.ceil(lg) + fx.Float32(127.0), fx.Float32(0.0)), fx.Float32(254.0))
    rescale = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(fx.Float32(127.0) - sb)))
    return sb, rescale


def _codes(y, rescale):
    q = [v * rescale for v in y]
    lo = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), q[0], q[1], False), q[2], q[3], True)
    hi = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), q[4], q[5], False), q[6], q[7], True)
    return [lo, hi]


def _scale_off(m, g):
    return (((((m // 32) * SCALE_K1 + g // 8) * 4 + g % 4) * 16 + m % 16) * 2 + (g % 8) // 4) * 2 + (m % 32) // 16


def _xcd_row(bid, m):
    x, k = bid % 8, bid // 8
    q8, r8 = m // 8, m % 8
    extra = x < r8
    row = x * q8 + extra.select(x, r8) + k
    return row, k < q8 + extra.select(fx.Int32(1), fx.Int32(0))


def _swiglu(gate, up):
    out = []
    for gv, uv in zip(gate, up):
        sig = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp(-gv))
        out.append((gv * sig) * uv)
    return _bf(out)


@functools.cache
def compile_swiglu_mxfp8():
    name = f"swiglu_mxfp8_i{I}"

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(i32_m: fx.Int32, i32_sx: fx.Int32, arg_x: fx.Int64, arg_q: fx.Int64,
               arg_s: fx.Int64, i64_q_bytes: fx.Int64, i64_s_bytes: fx.Int64):
        _set_fp16_ovfl()
        tx = fx.thread_idx.x
        row, live = _xcd_row(fx.block_idx.x, i32_m)
        if live:
            xr = buffer_ops.create_buffer_resource_from_addr(
                arg_x + fx.Int64(row) * fx.Int64(i32_sx * 2), num_records_bytes=4 * I)
            qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i64_q_bytes)
            sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i64_s_bytes)
            gv = _unpack8(Vec(buffer_ops.buffer_load(xr, tx * 4, vec_width=4, dtype=fx.Int32)))
            uv = _unpack8(Vec(buffer_ops.buffer_load(xr, I // 2 + tx * 4, vec_width=4, dtype=fx.Int32)))
            y = _swiglu(gv, uv)
            sb, rescale = _e8m0(y)
            codes = _codes(y, rescale)
            buffer_ops.buffer_store(Vec.from_elements(codes, fx.Int32), qr, row * (I // 4) + tx * 2)
            if (tx % 4) == 0:
                buffer_ops.buffer_store(fx.Int32(sb.to(fx.Int32)).to(fx.Int8), sr,
                                        _scale_off(row, tx // 4), offset_is_bytes=True)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64, i64_q_bytes: fx.Int64,
               i64_s_bytes: fx.Int64, i32_m: fx.Int32, i32_sx: fx.Int32, stream: fx.Stream):
        kernel(i32_m, i32_sx, arg_x, arg_q, arg_s, i64_q_bytes, i64_s_bytes).launch(
            grid=(fx.Int64((i32_m + 7) // 8 * 8), 1, 1), block=(NT, 1, 1), stream=stream)
    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch


def swiglu_mxfp8(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """gate_up bf16 [m, 2I] -> (codes e4m3 [m, I] row-major, scales u8 [pad32(m), I/32] AITER layout)."""
    m = gate_up.shape[0]
    assert gate_up.dtype == torch.bfloat16 and gate_up.ndim == 2 and gate_up.shape[1] == 2 * I and gate_up.stride(1) == 1
    dev = gate_up.device
    codes = torch.empty((m, I), dtype=torch.float8_e4m3fn, device=dev)
    scales = torch.empty(((m + 31) // 32 * 32, I // 32), dtype=torch.uint8, device=dev)
    if m:
        _run_compiled(compile_swiglu_mxfp8(), gate_up.data_ptr(), codes.data_ptr(), scales.data_ptr(),
                      codes.numel(), scales.numel(), m, gate_up.stride(0), torch.cuda.current_stream())
    return codes, scales
