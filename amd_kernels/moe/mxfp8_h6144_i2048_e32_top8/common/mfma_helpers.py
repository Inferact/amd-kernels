# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/FlyDSL (https://github.com/ROCm/FlyDSL),
# kernels/gemm/fp4_gemm_4wave.py at 741f3d6d32:
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""Shared FlyDSL math, quantization, MFMA, and G2S helpers for the MXFP4 MoE prefill kernels.

``Mfma16x16x128Fp8`` and ``_G2SCM`` build on the 4-wave scaled MFMA and ``G2SLoaderAsm`` helpers from ROCm/FlyDSL
(https://github.com/ROCm/FlyDSL, ``kernels/gemm/fp4_gemm_4wave.py``).
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

from .loaders import G2SLoaderAsm, _asm_void, _uniform_i32

SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
BLOCK_K = 128

_MFMA_RESULT_WAIT = "s_nop 7\n s_nop 7\n s_nop 7"


def _raw(x):
    return fx.as_ir_value(x)


def _fmed3(a, b, c):
    """rocdl.fmed3 -> v_med3_f32: exact median for finite inputs."""
    return fx.Float32(
        _rocdl.fmed3(_T.f32, *[fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)])
    )


def _fmax3_abs(a, b, c):
    """v_max3_f32 with |.| source modifiers: exact max of 3 absolute values."""
    return fx.Float32(
        _llvm.inline_asm(
            _T.f32,
            [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
            "v_max3_f32 $0, |$1|, |$2|, |$3|",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _i32_max(a, b):
    return (a > b).select(a, b)


def _pk_max_u16(a, b):
    va = _llvm.BitcastOp(_T.i16x2, _raw(fx.Int32(a))).result
    vb = _llvm.BitcastOp(_T.i16x2, _raw(fx.Int32(b))).result
    return fx.Int32(_llvm.BitcastOp(_T.i32, _llvm.intr_umax(va, vb)).result)


def _amax_bf16(dwords):
    """max |x| over 2 * len(dwords) bf16 values, as a 16-bit bf16 pattern in an i32."""
    m = None
    for d in dwords:
        a = fx.Int32(d) & fx.Int32(0x7FFF7FFF)
        m = a if m is None else _pk_max_u16(m, a)
    lo, hi = m & fx.Int32(0xFFFF), m >> 16
    return (lo > hi).select(lo, hi)


def _e8m0_bf16(amax_bits):
    """(scale byte, conversion scale) for a 32-element MXFP8 block from bf16 amax bits."""
    t = (fx.Int32(amax_bits) + fx.Int32(0x1F)) >> 7
    sb = _i32_max(t, fx.Int32(8)) - fx.Int32(8)
    scale = ((_i32_max(t, fx.Int32(9)) - fx.Int32(8)) << 23).bitcast(fx.Float32)
    return sb, scale


def _quant_bf16(dwords, scale):
    """dwords of bf16 pairs -> half as many dwords of e4m3 fp8 codes."""
    out = []
    for i in range(0, len(dwords), 2):
        pair0 = _llvm.BitcastOp(_T.bf16x2, _raw(fx.Int32(dwords[i]))).result
        pair1 = _llvm.BitcastOp(_T.bf16x2, _raw(fx.Int32(dwords[i + 1]))).result
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(
            _T.i16x2, _llvm.mlir_undef(_T.i16x2), pair0, _raw(scale), False
        )
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(_T.i16x2, w, pair1, _raw(scale), True)
        out.append(fx.Int32(_llvm.BitcastOp(_T.i32, w).result))
    return Vec.from_elements(out, fx.Int32)


class Mfma16x16x128Fp8:
    """Base 16x16x128 scaled MFMA quadrant scheduler with AGPR-pinned accumulators."""

    def __init__(self, n_tiles_a, n_tiles_b, fp6=False, fp6_paired=False):
        assert n_tiles_a % 2 == 0
        self.n_tiles_a = n_tiles_a
        self.n_tiles_b = n_tiles_b
        self.fp6 = fp6
        self.paired = fp6_paired
        self.res_ty = Vec.make_type(4, fx.Float32)

    def idx(self, i, j):
        return i * self.n_tiles_b + j

    def _order(self):
        order = []
        j0s = list(range(0, self.n_tiles_b, 2))
        for n, i0 in enumerate(range(0, self.n_tiles_a, 2)):
            for j0 in reversed(j0s) if n % 2 else j0s:
                order += [(i0 + di, j0 + dj) for di in range(2) for dj in range(2)]
        return order

    def hold(self, c, wait=""):
        """Pin AGPR accumulators in place after optional wait states."""
        if wait:
            _llvm.inline_asm(None, [], wait, "", has_side_effects=True)
        return [
            _llvm.inline_asm(
                self.res_ty, [fx.as_ir_value(v)], "", "=a,0", has_side_effects=True
            )
            for v in c
        ]


class _G2SCM(G2SLoaderAsm):
    """G2SLoaderAsm with a cache-policy suffix on direct-to-LDS loads."""

    def __init__(self, *args, cm="", **kwargs):
        super().__init__(*args, **kwargs)
        self._CM = cm

    def _emit(self, lds_dst, k_offset, step):
        voff = self._voffset(step)
        soff = _uniform_i32(k_offset)
        stride = self._step_stride
        if step == 0:
            m0 = self._lds_base_sgpr(lds_dst)
            asm = (
                "s_mov_b32 m0, $0\nbuffer_load_dwordx4 $1, $2, $3 offen"
                + self._CM
                + " lds"
            )
            _asm_void([m0, voff, self.rsrc, soff], asm, "s,v,s,s", "~{scc}")
        else:
            asm = (
                f"s_add_u32 m0, {stride}, m0\nbuffer_load_dwordx4 $0, $1, $2 offen"
                + self._CM
                + " lds"
            )
            _asm_void([voff, self.rsrc, soff], asm, "v,s,s", "~{scc}")
