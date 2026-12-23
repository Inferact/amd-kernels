# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer key LayerNorm + interleaved RoPE + e4m3 16x16-shuffled page-cache insert, FlyDSL (gfx950).

The page-scale formula and the 16x16 shuffled page layout match vLLM's ROCm sparse-MLA indexer K-cache insert
(``vllm/v1/attention/ops/rocm_aiter_mla_sparse.py``, Apache-2.0)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

NW = 4
D = 128
ROT = 64
PAGE = 64
PAGE_BYTES = 8448
FP8_MAX = 448.0
FLOOR = 1e-4
HWREG_MODE_FP16_OVFL = 0x0C
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _dpp_f(x, ctrl, row_mask=0xF, bank_mask=0xF):
    r = _rocdl_ops.update_dpp(
        T.i32, _llvm.mlir_undef(T.i32), fx.as_ir_value(_bits(x)), ctrl, row_mask, bank_mask, True
    )
    return fx.Int32(r).bitcast(fx.Float32)


def _permlane_swap(op, a, b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(a), fx.as_ir_value(b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(_llvm.extractvalue(T.i32, res, [1]))


def _xlane4(x, op):
    a, b = _permlane_swap(_rocdl_ops.permlane32_swap, _bits(x), _bits(x))
    m = op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    a, b = _permlane_swap(_rocdl_ops.permlane16_swap, _bits(m), _bits(m))
    return op(a.bitcast(fx.Float32), b.bitcast(fx.Float32))


def _wave_sum(x):
    a = x + _dpp_f(x, 0xB1)
    a = a + _dpp_f(a, 0x4E)
    a = a + _dpp_f(a, 0x141)
    a = a + _dpp_f(a, 0x140)
    return _xlane4(a, lambda p, q: p + q)


def _wave_max(x):
    a = fx.max(x, _dpp_f(x, 0xB1))
    a = fx.max(a, _dpp_f(a, 0x4E))
    a = fx.max(a, _dpp_f(a, 0x141))
    a = fx.max(a, _dpp_f(a, 0x140))
    return _xlane4(a, lambda p, q: fx.max(p, q))


def _lane_xor_f(x, off):
    v = _bits(x)
    if off == 8:
        y = update_dpp_i32(v, v, 0x118, 0xF, 0xC, False)
        b = update_dpp_i32(y, v, 0x108, 0xF, 0x3, False)
    elif off == 4:
        y = update_dpp_i32(v, v, 0x114, 0xF, 0xA, False)
        b = update_dpp_i32(y, v, 0x104, 0xF, 0x5, False)
    elif off == 2:
        b = update_dpp_i32(v, v, 0x4E, 0xF, 0xF, False)
    else:
        b = update_dpp_i32(v, v, 0xB1, 0xF, 0xF, False)
    return fx.Int32(b).bitcast(fx.Float32)


def _rsq(x):
    return fx.Float32(_rocdl_ops.rsq(T.f32, fx.as_ir_value(fx.Float32(x))))


def _set_fp16_ovfl():
    _llvm.call_intrinsic(
        None, "llvm.amdgcn.s.setreg", [fx.Int32(HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()], [], []
    )


def _e4m3x2(a, b):
    v2i16 = _ir.VectorType.get([2], _ir.IntegerType.get_signless(16))
    res = _llvm.call_intrinsic(
        v2i16,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            _llvm.bitcast(v2i16, fx.as_ir_value(fx.Int32(0))),
            fx.as_ir_value(fx.Float32(a)),
            fx.as_ir_value(fx.Float32(b)),
            fx.as_ir_value(fx.Float32(1.0)),
            fx.Boolean(False).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(_llvm.bitcast(T.i32, res))


def _quant_scale(amax):
    ratio = fx.max(fx.Float32(amax), fx.Float32(FLOOR)) / fx.Float32(FP8_MAX)
    exp_bits = (_bits(ratio) + fx.Int32(0x7FFFFF)) & fx.Int32(0x7F800000)
    scale = exp_bits.bitcast(fx.Float32)
    inv = (fx.Int32(0x7F000000) - exp_bits).bitcast(fx.Float32)
    return scale, inv


def compile_indexer_k_norm_rope_fp8_insert(cs_bf16: bool, rot_start: int):
    assert rot_start in (0, 64)
    name = f"indexer_k_norm_rope_fp8_insert_d{D}_rot{ROT}_p{PAGE}_r{rot_start}" + ("_csbf16" if cs_bf16 else "")
    CS_B = 2 if cs_bf16 else 4

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_k: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_nw: fx.Int64,
        arg_nb: fx.Int64,
        i32_eps: fx.Int32,
        arg_slot: fx.Int64,
        arg_cache: fx.Int64,
        i64_page_stride: fx.Int64,
    ):
        _set_fp16_ovfl()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        tok = bx * NW + wave
        if tok < i32_n:
            kr = buffer_ops.create_buffer_resource_from_addr(arg_k + fx.Int64(tok) * (D * 2), num_records_bytes=D * 2)
            x0 = (fx.Int32(buffer_ops.buffer_load(kr, lane, vec_width=1, dtype=T.i16)) << 16).bitcast(fx.Float32)
            x1 = (fx.Int32(buffer_ops.buffer_load(kr, lane + 64, vec_width=1, dtype=T.i16)) << 16).bitcast(fx.Float32)
            mean = _wave_sum(x0 + x1) * fx.Float32(1.0 / D)
            d0, d1 = x0 - mean, x1 - mean
            rstd = _rsq(_wave_sum(d0 * d0 + d1 * d1) * fx.Float32(1.0 / D) + i32_eps.bitcast(fx.Float32))
            nwr = buffer_ops.create_buffer_resource_from_addr(arg_nw, num_records_bytes=D * 4)
            nbr = buffer_ops.create_buffer_resource_from_addr(arg_nb, num_records_bytes=D * 4)
            w0 = fx.Float32(buffer_ops.buffer_load(nwr, lane, vec_width=1, dtype=T.f32))
            w1 = fx.Float32(buffer_ops.buffer_load(nwr, lane + 64, vec_width=1, dtype=T.f32))
            b0 = fx.Float32(buffer_ops.buffer_load(nbr, lane, vec_width=1, dtype=T.f32))
            b1 = fx.Float32(buffer_ops.buffer_load(nbr, lane + 64, vec_width=1, dtype=T.f32))
            y0 = (d0 * rstd) * w0 + b0
            y1 = (d1 * rstd) * w1 + b1
            posr = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
            pos = fx.Int32(buffer_ops.buffer_load(posr, tok * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
            csr = buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * CS_B)
            )
            half = lane // 2
            if fx.const_expr(cs_bf16):
                cw = fx.Int32(
                    buffer_ops.buffer_load(csr, pos * ROT + half, vec_width=1, dtype=T.i16)
                )
                sw = fx.Int32(
                    buffer_ops.buffer_load(csr, pos * ROT + 32 + half, vec_width=1, dtype=T.i16)
                )
                cv = (cw << 16).bitcast(fx.Float32)
                sv = (sw << 16).bitcast(fx.Float32)
            else:
                cv = fx.Float32(buffer_ops.buffer_load(csr, pos * ROT + half, vec_width=1, dtype=T.f32))
                sv = fx.Float32(buffer_ops.buffer_load(csr, pos * ROT + 32 + half, vec_width=1, dtype=T.f32))
            odd = (lane & 1) != 0
            if fx.const_expr(rot_start == 0):
                p0 = _lane_xor_f(y0, 1)
                y0 = odd.select(fx.math.fma(p0, sv, y0 * cv), fx.math.fma(p0, -sv, y0 * cv))
            else:
                p1 = _lane_xor_f(y1, 1)
                y1 = odd.select(fx.math.fma(p1, sv, y1 * cv), fx.math.fma(p1, -sv, y1 * cv))
            amax = _wave_max(fx.max(fx.math.absf(y0), fx.math.absf(y1)))
            scale, inv = _quant_scale(amax)
            lim = fx.Float32(FP8_MAX)
            q0 = fx.min(fx.max(y0 * inv, -lim), lim)
            q1 = fx.min(fx.max(y1 * inv, -lim), lim)
            codes = _e4m3x2(q0, q1)
            b_lo = codes & 0xFF
            b_hi = (codes >> 8) & 0xFF
            sr = buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=fx.Int64(i32_n) * 8)
            slot = fx.Int32(buffer_ops.buffer_load(sr, tok * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
            ok = slot >= 0
            s0 = ok.select(slot, fx.Int32(0))
            pg, off = s0 // PAGE, s0 % PAGE
            page_addr = arg_cache + fx.Int64(pg) * i64_page_stride
            tt, tin = off // 16, off % 16
            ct, ci = lane // 16, lane % 16
            base0 = fx.Int64(tt) * 2048 + fx.Int64(ct) * 256 + fx.Int64(tin) * 16 + fx.Int64(ci)
            base1 = base0 + fx.Int64(4) * 256
            cr = buffer_ops.create_buffer_resource_from_addr(page_addr, num_records_bytes=PAGE_BYTES)
            buffer_ops.buffer_store(b_lo.to(fx.Int8), cr, base0, mask=ok, offset_is_bytes=True)
            buffer_ops.buffer_store(b_hi.to(fx.Int8), cr, base1, mask=ok, offset_is_bytes=True)
            if lane == 0:
                sb = fx.Int64(8192) + fx.Int64(off) * 4
                buffer_ops.buffer_store(scale, cr, sb, mask=ok, offset_is_bytes=True)

    @flyc.jit
    def launch(
        arg_k: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_nw: fx.Int64,
        arg_nb: fx.Int64,
        i32_eps: fx.Int32,
        arg_slot: fx.Int64,
        arg_cache: fx.Int64,
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        i64_page_stride: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(i32_n, i32_cs_rows, arg_k, arg_pos, arg_cs, arg_nw, arg_nb, i32_eps, arg_slot, arg_cache, i64_page_stride).launch(
            grid=(fx.Int64((i32_n + (NW - 1)) // NW), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
