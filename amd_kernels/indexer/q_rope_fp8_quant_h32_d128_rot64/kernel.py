# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer query interleaved RoPE + e4m3 quant and scaled head weights, FlyDSL (gfx950).

A wave is 4 heads of one token, 16 lanes a head and 8 contiguous dims a lane. The 8 lanes of the RoPE half
(``rot_start // 8`` .. ``+ 7`` of 16) rotate their four pairs in fp32; then every head's 128-dim amax is reduced
across its 16 lanes with a DPP xor tree and quantized with one ue8m0 power-of-two scale. The e4m3 scale floor,
power-of-two scale and weight scaling match vLLM's ROCm fused DeepSeek-V3.2 indexer query kernel
(``vllm/models/deepseek_v32/common/kernels.py``, Apache-2.0).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

NW = 4
H = 32
D = 128
ROT = 64
HPW = 4
S = H // HPW
FP8_MAX = 448.0
FLOOR = 1e-4
HWREG_MODE_FP16_OVFL = 0x0C
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _unpack8(v):
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _unpack4(v):
    out = []
    for i in range(2):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _lane_xor(v, off):
    """``v`` of lane ``lane ^ off`` within a 16-lane row (i32)."""
    v = fx.Int32(v)
    if off == 8:
        y = update_dpp_i32(v, v, 0x118, 0xF, 0xC, False)
        return fx.Int32(update_dpp_i32(y, v, 0x108, 0xF, 0x3, False))
    if off == 4:
        y = update_dpp_i32(v, v, 0x114, 0xF, 0xA, False)
        return fx.Int32(update_dpp_i32(y, v, 0x104, 0xF, 0x5, False))
    if off == 2:
        return fx.Int32(update_dpp_i32(v, v, 0x4E, 0xF, 0xF, False))
    return fx.Int32(update_dpp_i32(v, v, 0xB1, 0xF, 0xF, False))


def _set_fp16_ovfl():
    _llvm.call_intrinsic(
        None, "llvm.amdgcn.s.setreg", [fx.Int32(HWREG_MODE_FP16_OVFL).ir_value(), fx.Int32(1).ir_value()], [], []
    )


def _e4m3x2(a, b):
    """Two fp32 -> e4m3fn bytes 0 (a) and 1 (b) in the low 16 bits (scale 1)."""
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
    """(scale f32, inv_scale f32) of ue8m0 ``exp2(ceil(log2(max(amax, 1e-4) / 448)))``."""
    ratio = fx.max(fx.Float32(amax), fx.Float32(FLOOR)) / fx.Float32(FP8_MAX)
    exp_bits = (_bits(ratio) + fx.Int32(0x7FFFFF)) & fx.Int32(0x7F800000)
    scale = exp_bits.bitcast(fx.Float32)
    inv = (fx.Int32(0x7F000000) - exp_bits).bitcast(fx.Float32)
    return scale, inv


def _load_cs(cs_r, pos, jl, cs_bf16: bool):
    if cs_bf16:
        cw = Vec(buffer_ops.buffer_load(cs_r, pos * (ROT // 2) + jl * 2, vec_width=2, dtype=fx.Int32))
        sw = Vec(buffer_ops.buffer_load(cs_r, pos * (ROT // 2) + 16 + jl * 2, vec_width=2, dtype=fx.Int32))
        return _unpack4(cw), _unpack4(sw)
    cv = Vec(buffer_ops.buffer_load(cs_r, pos * ROT + jl * 4, vec_width=4, dtype=T.f32))
    sv = Vec(buffer_ops.buffer_load(cs_r, pos * ROT + 32 + jl * 4, vec_width=4, dtype=T.f32))
    return [fx.Float32(cv[i]) for i in range(4)], [fx.Float32(sv[i]) for i in range(4)]


def compile_q_rope_fp8_quant(cs_bf16: bool, w_bf16: bool, rot_start: int):
    """``cs_bf16`` / ``w_bf16``: cos | sin cache / head weights are bf16 (else fp32)."""
    assert rot_start in (0, 64)
    name = (
        f"q_rope_fp8_quant_h{H}_d{D}_rot{ROT}_r{rot_start}"
        + ("_csbf16" if cs_bf16 else "")
        + ("_wbf16" if w_bf16 else "")
    )
    CS_B = 2 if cs_bf16 else 4
    W_B = 2 if w_bf16 else 4
    ROT_LANE = rot_start // 8

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        arg_q: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_w: fx.Int64,
        arg_qo: fx.Int64,
        arg_wo: fx.Int64,
        i32_wscale: fx.Int32,
    ):
        _set_fp16_ovfl()
        tx, bx = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wid = bx * NW + wave
        tok = wid // S
        w4 = wid % S
        if tok < i32_n:
            head = w4 * HPW + lane // 16
            lh = lane % 16
            xr = buffer_ops.create_buffer_resource_from_addr(
                arg_q + fx.Int64(tok) * (H * D * 2), num_records_bytes=H * D * 2
            )
            x = _unpack8(Vec(buffer_ops.buffer_load(xr, head * (D // 2) + lh * 4, vec_width=4, dtype=fx.Int32)))
            pos_r = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
            pos = fx.Int32(buffer_ops.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
            cs_r = buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * CS_B)
            )
            rlane = lh - ROT_LANE
            rope = (rlane >= 0) & (rlane < 8)
            jl = rope.select(rlane, fx.Int32(0))
            cv, sv = _load_cs(cs_r, pos, jl, cs_bf16)
            y = []
            for i in range_constexpr(4):
                e, o = x[2 * i], x[2 * i + 1]
                y += [rope.select(e * cv[i] - o * sv[i], e), rope.select(o * cv[i] + e * sv[i], o)]
            amax_b = fx.math.absf(y[0]).bitcast(fx.Int32)
            for v in y[1:]:
                amax_b = fx.max(amax_b, fx.math.absf(v).bitcast(fx.Int32))
            for off in (8, 4, 2, 1):
                amax_b = fx.max(amax_b, _lane_xor(amax_b, off))
            scale_b, inv = _quant_scale(amax_b.bitcast(fx.Float32))
            y = [v * inv for v in y]
            c01 = _e4m3x2(y[0], y[1])
            c23 = _e4m3x2(y[2], y[3])
            c45 = _e4m3x2(y[4], y[5])
            c67 = _e4m3x2(y[6], y[7])
            q0 = (c01 & 0xFFFF) | ((c23 & 0xFFFF) << 16)
            q1 = (c45 & 0xFFFF) | ((c67 & 0xFFFF) << 16)
            row = tok * H + head
            qo = buffer_ops.create_buffer_resource_from_addr(arg_qo, num_records_bytes=fx.Int64(i32_n) * (H * D))
            buffer_ops.buffer_store(Vec.from_elements([q0, q1], dtype=fx.Int32), qo, row * (D // 4) + lh * 2)
            if lh == 0:
                wr = buffer_ops.create_buffer_resource_from_addr(
                    arg_w, num_records_bytes=fx.Int64(i32_n) * (H * W_B)
                )
                if fx.const_expr(w_bf16):
                    wv = fx.Int32(
                        buffer_ops.buffer_load(wr, tok * H + head, vec_width=1, dtype=T.i16)
                    )
                    wf = (wv << 16).bitcast(fx.Float32)
                else:
                    wf = fx.Float32(
                        buffer_ops.buffer_load(wr, tok * H + head, vec_width=1, dtype=T.f32)
                    )
                wout = (wf * scale_b) * i32_wscale.bitcast(fx.Float32)
                wo = buffer_ops.create_buffer_resource_from_addr(arg_wo, num_records_bytes=fx.Int64(i32_n) * (H * 4))
                buffer_ops.buffer_store(wout, wo, tok * H + head)

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_w: fx.Int64,
        arg_qo: fx.Int64,
        arg_wo: fx.Int64,
        i32_n: fx.Int32,
        i32_cs_rows: fx.Int32,
        i32_wscale: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(i32_n, i32_cs_rows, arg_q, arg_pos, arg_cs, arg_w, arg_qo, arg_wo, i32_wscale).launch(
            grid=(fx.Int64((i32_n * S + (NW - 1)) // NW), 1, 1), block=(64 * NW, 1, 1), stream=stream
        )

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
