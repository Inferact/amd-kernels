# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shared FlyDSL helpers and constants of the GLM-5.4 sparse MLA decode kernel (64 heads, latent 512 + RoPE 64, e4m3 KV).

The helpers are adapted from ``sparse_mla_decode_fp8kv_h64_d512_rot64/kernel.py`` (same project). The KV row is 576
bytes: a 512-byte latent (K_nope and V) followed by 64 RoPE bytes; the Row layout and MFMA helpers are unchanged.
"""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

NW = 8  # waves per workgroup: 4 QK / softmax waves, 4 PV waves
BN = 64  # keys per tile
D = 512  # latent dim = V width = LDS nope row bytes
H = 64  # query heads
ROPE = 64  # RoPE dims appended to the latent in q and KV rows
DK = D + ROPE  # global q and KV row bytes
TILE_B = BN * D
MAXK = 2176  # keys per row (top-2048 prefix + 128-key window)
MAX_KEYS = MAXK
PPITCH = 80  # P row bytes: 64 + 16 pad (8 lanes' 16 B pieces on distinct banks)
LAZY = 4.0  # headroom and lazy-reference step (log2)
EMAX = 40.0  # a tile whose exponent is more than this above the reference restarts the accumulator at its own
PQ = math.log2(448.0) - LAZY  # P = 2^(s - M + PQ) <= 448 for the integer M >= the block's max score - LAZY
LOG2E = 1.4426950408889634
# kernel arguments preloaded into SGPRs (the first 64 bytes) instead of s_load'ed
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}
STAGES = 3


def _raw(v):
    return v.ir_value() if (not isinstance(v, _ir.Value) and hasattr(v, "ir_value")) else v


def _lds_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(addr)))


def _g_ptr(addr):
    return _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<1>"), _raw(fx.Int64(addr)))


def _ld128(addr):
    return Vec(_llvm.load(T.vec(4, T.i32), _lds_ptr(addr), alignment=16))


def _st64(addr, v):
    _llvm.store(_raw(v), _lds_ptr(addr), alignment=8)


def _tr8(addr):
    return Vec(_rocdl_ods.ds_read_tr8_b64(T.vec(2, T.i32), _lds_ptr(addr)).result)


def _ld_f32(addr):
    return fx.Float32(_llvm.load(T.f32, _lds_ptr(addr), alignment=4))


def _st_f32(addr, v):
    _llvm.store(_raw(fx.Float32(v)), _lds_ptr(addr), alignment=4)


def _ld_inv_i32(addr):
    """A uniform, read-only i32 (an ``s_load``)."""
    p = _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<4>"), _raw(fx.Int64(addr)))
    return fx.Int32(_llvm.LoadOp(T.i32, p, alignment=4, invariant=True).result)


def _ld_inv_f32(addr):
    p = _llvm.inttoptr(_ir.Type.parse("!llvm.ptr<4>"), _raw(fx.Int64(addr)))
    return fx.Float32(_llvm.LoadOp(T.f32, p, alignment=4, invariant=True).result)


def _barrier():
    _llvm.inline_asm(None, [], "s_waitcnt lgkmcnt(0)\ns_barrier", "~{memory}", has_side_effects=True)


def _waitcnt_vm(n):
    _llvm.inline_asm(None, [], f"s_waitcnt vmcnt({n})", "~{memory}", has_side_effects=True)


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _permlane_swap(op, d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(_llvm.extractvalue(T.i32, res, [1]))


def _maxf_nn(a, b):
    fm = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result)


def _xlane4(x, op):
    """``op`` over lanes L, L ^ 16, L ^ 32, L ^ 48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _valu(asm, *ops):
    """One unpacked fp32 VALU op as inline asm (LLVM pairs plain fp32 ops into v_pk_*, which cannot issue while the
    other wave's MFMA is in flight)."""
    return fx.Float32(
        _llvm.inline_asm(
            T.f32, [fx.as_ir_value(fx.Float32(o)) for o in ops], asm, "=v" + ",v" * len(ops), has_side_effects=False
        )
    )


def _afma(a, b, c):
    return _valu("v_fma_f32 $0, $1, $2, $3", a, b, c)


def _aadd(a, b):
    return _valu("v_add_f32 $0, $1, $2", a, b)


def _asub(a, b):
    return _valu("v_sub_f32 $0, $1, $2", a, b)


def _amul(a, b):
    return _valu("v_mul_f32 $0, $1, $2", a, b)


def _asub_t(a, b):
    return _valu("s_nop 0\n\tv_sub_f32 $0, $1, $2", a, b)


def _exp2(x):
    return fx.Float32(_rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _pk_fp8(a, b, old, hi):
    return fx.Int32(
        _rocdl_ods.cvt_pk_fp8_f32(
            T.i32,
            fx.as_ir_value(fx.Float32(a)),
            fx.as_ir_value(fx.Float32(b)),
            fx.as_ir_value(fx.Int32(old)),
            hi,
        )
    )


def _pack4_fp8(x0, x1, x2, x3):
    """Four fp32 -> a dword of four e4m3 bytes, ``x0`` the lowest."""
    lo = _pk_fp8(x0, x1, fx.Int32(_llvm.mlir_undef(T.i32)), False)
    return _pk_fp8(x2, x3, lo, True)


def _unpack2_fp8(word, hi):
    v = Vec(_rocdl.cvt_pk_f32_fp8(Vec.make_type(2, fx.Float32), fx.as_ir_value(word), hi))
    return v[0], v[1]


def _pk_bf16(a, b):
    """Two fp32 -> a dword of two bf16 (RNE), ``a`` low."""
    return fx.Int32(
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


def _mfma16(a8, b8, acc4):
    """v_mfma_scale_f32_16x16x128_f8f6f4, e4m3 x e4m3, unit scales. Lane (i, q) holds A[i][32 q + e], B[32 q + e][i],
    e = 0..31 (8 dwords), and gets D[4 q + r][i]."""
    zero = fx.as_ir_value(fx.Int32(0))
    e4m3 = _ir.Attribute.parse("#rocdl.matrix_format<fp8_e4m3>")
    sel = _ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    return Vec(
        _rocdl_ods.mfma_scale_f32_16x16x128_f8f6f4(
            Vec.make_type(4, fx.Float32),
            fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(acc4),
            e4m3, e4m3, sel, zero, sel, zero,
        ).result
    )  # fmt: skip


def _mfma32(a8, b8, acc16):
    """v_mfma_scale_f32_32x32x64_f8f6f4: lane (i, h) holds A[i][32 h + e], B[32 h + e][i] (8 dwords) and gets
    D[8 (r // 4) + 4 h + r % 4][i] in register r."""
    zero = fx.as_ir_value(fx.Int32(0))
    e4m3 = _ir.Attribute.parse("#rocdl.matrix_format<fp8_e4m3>")
    sel = _ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    return Vec(
        _rocdl_ods.mfma_scale_f32_32x32x64_f8f6f4(
            Vec.make_type(16, fx.Float32),
            fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(acc16),
            e4m3, e4m3, sel, zero, sel, zero,
        ).result
    )  # fmt: skip


def _mfma32s(a8, b8, acc16, sc_b):
    """``_mfma32`` with the E8M0 scale of the B operand's K block: lane (j, h) gives the scale (low byte of ``sc_b``)
    of block h of column j; a block is bytes 16 h' .. 16 h' + 15 of the lanes' 32 operand bytes (both lane halves).
    A has unit scales."""
    e4m3 = _ir.Attribute.parse("#rocdl.matrix_format<fp8_e4m3>")
    sel = _ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0)
    return Vec(
        _rocdl_ods.mfma_scale_f32_32x32x64_f8f6f4(
            Vec.make_type(16, fx.Float32),
            fx.as_ir_value(a8), fx.as_ir_value(b8), fx.as_ir_value(acc16),
            e4m3, e4m3, sel, fx.as_ir_value(fx.Int32(127)), sel, fx.as_ir_value(sc_b),
        ).result
    )  # fmt: skip


def _cat8(lo4, hi4):
    return Vec.from_elements([lo4[k] for k in range(4)] + [hi4[k] for k in range(4)], fx.Int32)


def swz(kappa):
    """The 16-byte piece index of a row is XORed with this: bits 0-1 of the row, bit 2 = row bit 2 ^ row bit 4."""
    return (kappa & 3) | ((((kappa >> 2) ^ (kappa >> 4)) & 1) << 2)

