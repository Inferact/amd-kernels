# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""K norm + NeoX RoPE (all 128 dims) + bf16 K / V inserts of the context rows of every draft layer, FlyDSL (gfx950),
one launch.

A row is ``nl x [k (nkv) | v (nkv)]`` 128-dim heads (the fused context K / V projection). Sixteen lanes take one head,
lane j holding dims 8j..8j+7 (one 16-byte load); a wave holds 4 heads, every lane runs the same code and the role
(K or V) only picks the stored value. Norm: lane j adds its 8 squares in order, the lanes add by xor 1, 2, 4, 8
(the tree of vLLM's block reduce; fp32 addition commutes, so every lane gets the same bits), ``r = v_rsq_f32(sum /
128 + eps)``, ``n = bf16((x * r) * w)``. RoPE: dim d < 64 pairs with d + 64 in lane j ^ 8 (DPP row_ror 8);
``o = fma(n, cos, -/+ (n' * sin))`` in fp32, rounded to bf16 once. V is stored as given. Insert at ``slot`` (< 0, or
a token at or past the slots given: skipped) into ``[pages, nkv, page, 256]`` (K 128 | V 128) with 64-bit addresses
(a layer's cache can be a view of a pool larger than 4 GB).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

NW = 4  # waves per workgroup
D = 128
ROT = 128
HALF = ROT // 2
GL = 16  # lanes per head
HPB = NW * 64 // GL  # heads per workgroup
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _bf16x8(v):
    """8 fp32 of 4 dwords of bf16 pairs (low half first)."""
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _pk_bf16(a, b):
    """Two fp32 -> two RNE bf16 in a dword (v_cvt_pk_bf16_f32), ``a`` low."""
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


def _dpp(src, ctrl, old=None, bank_mask=0xF):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(old)
    full = old is None and bank_mask == 0xF
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(fx.Int32(src)), ctrl, 0xF, bank_mask, full))


def _xor_lane(v, m):
    """Lane ``l ^ m`` (m = 1, 2, 4, 8) of an i32."""
    if m == 1:
        return _dpp(v, 0xB1)  # quad_perm [1, 0, 3, 2]
    if m == 2:
        return _dpp(v, 0x4E)  # quad_perm [2, 3, 0, 1]
    if m == 4:
        return _dpp(v, 0x104, old=_dpp(v, 0x114, bank_mask=0xA), bank_mask=0x5)  # row_shl 4 | row_shr 4
    assert m == 8
    return _dpp(v, 0x128)  # row_ror 8


def _xor_f(x, m):
    return _xor_lane(_bits(x), m).bitcast(fx.Float32)


def _gptr(addr, ty, align):
    return fx.inttoptr(fx.PointerType.get(ty, address_space=fx.AddressSpace.Global, alignment=align), fx.Int64(addr))


def _gstore(addr, words):
    nb = 4 * len(words)
    _llvm.StoreOp(
        fx.as_ir_value(Vec.from_elements(words, fx.Int32)), _gptr(addr, T.i32, nb).llvm_ptr, alignment=nb
    )


@launcher
def compile_kv_norm_rope_insert(nkv: int, nl: int, block_size: int):
    """``nl`` layers of ``nkv`` K + ``nkv`` V heads a row; the caches come from a pointer table of ``nl`` bf16
    caches."""
    S = nl * 2 * nkv  # heads a row
    BS = block_size
    name = f"kv_norm_rope_insert_d128_rot128_kv{nkv}_l{nl}_p{BS}_bf16"

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_n: fx.Int32,  # rows
        i32_row_st: fx.Int32,  # input row stride (elements, multiple of 8)
        arg_x: fx.Int64,  # [n, row stride] bf16
        arg_pos: fx.Int64,  # [n] i64
        arg_cs: fx.Int64,  # cos_sin_cache [i32_cs_rows, 128] bf16 (cos 64 | sin 64)
        arg_kw: fx.Int64,  # K norm weights [nl, 128] bf16
        arg_kv: fx.Int64,  # pointer table [nl] i64
        arg_slot: fx.Int64,  # i64 slots; layer l at + l * i32_slot_st
        i32_slot_st: fx.Int32,
        i32_nsl: fx.Int32,  # slots given: tokens >= i32_nsl are not inserted
        i32_eps: fx.Int32,  # fp32 bits
        i32_cs_rows: fx.Int32,
        i64_page_b: fx.Int64,  # cache strides (bytes)
        i32_head_b: fx.Int32,
        i32_tok_b: fx.Int32,
    ):
        tx = fx.thread_idx.x
        j = tx % GL
        g = fx.block_idx.x * HPB + tx // GL
        tok = g // S
        s = g % S
        live = tok < i32_n
        x_r = buffer_ops.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=fx.Int64(i32_n) * fx.Int64(i32_row_st) * 2
        )
        xv = Vec(
            buffer_ops.buffer_load(
                x_r, tok * (i32_row_st >> 1) + s * (D // 2) + j * 4, vec_width=4, dtype=fx.Int32, mask=live
            )
        )
        lay = s // (2 * nkv)
        r = s % (2 * nkv)
        is_k = r < nkv
        h = r % nkv
        kv_side = live & (tok < i32_nsl)
        sl_r = buffer_ops.create_buffer_resource_from_addr(
            arg_slot, num_records_bytes=(fx.Int64((nl - 1) * i32_slot_st) + fx.Int64(i32_nsl)) * 8
        )
        slot = fx.Int32(
            buffer_ops.buffer_load(sl_r, (lay * i32_slot_st + tok) * 2, vec_width=1, dtype=fx.Int32, mask=kv_side)
        )
        pos_r = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
        pos = fx.Int32(buffer_ops.buffer_load(pos_r, tok * 2, vec_width=1, dtype=fx.Int32, mask=live))
        pos = (pos < 0).select(pos + i32_cs_rows, pos)
        cs_r = buffer_ops.create_buffer_resource_from_addr(
            arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 2)
        )
        cs_off = pos * (ROT // 2) + (j % 8) * 4
        cosv = Vec(buffer_ops.buffer_load(cs_r, cs_off, vec_width=4, dtype=fx.Int32))
        sinv = Vec(buffer_ops.buffer_load(cs_r, cs_off + HALF // 2, vec_width=4, dtype=fx.Int32))
        kw_r = buffer_ops.create_buffer_resource_from_addr(arg_kw, num_records_bytes=nl * D * 2)
        wv = Vec(buffer_ops.buffer_load(kw_r, lay * (D // 2) + j * 4, vec_width=4, dtype=fx.Int32))

        xs = _bf16x8(xv)
        ws = _bf16x8(wv)
        cs = _bf16x8(cosv)
        sn = _bf16x8(sinv)
        a = xs[0] * xs[0]
        for e in range_constexpr(7):
            a = a + xs[e + 1] * xs[e + 1]
        for m in (1, 2, 4, 8):
            a = a + _xor_f(a, m)
        rr = fx.Float32(fx.rocdl.rsq(T.f32, fx.as_ir_value(a * fx.Float32(1.0 / D) + i32_eps.bitcast(fx.Float32))))
        yw = [_pk_bf16((xs[2 * e] * rr) * ws[2 * e], (xs[2 * e + 1] * rr) * ws[2 * e + 1]) for e in range_constexpr(4)]
        y = _bf16x8(yw)
        p = _bf16x8([_xor_lane(w, 8) for w in yw])
        first = j < 8
        o = []
        for e in range_constexpr(8):
            ps = p[e] * sn[e]
            o.append(fx.math.fma(y[e], cs[e], first.select(-ps, ps)))
        ow = [_pk_bf16(o[2 * e], o[2 * e + 1]) for e in range_constexpr(4)]

        ok = kv_side & (slot >= 0)
        slot = ok.select(slot, fx.Int32(0))
        base = fx.Int64(_gptr(arg_kv, T.i64, 8)[lay])
        addr = (
            base
            + fx.Int64(slot // BS) * i64_page_b
            + fx.Int64(h * i32_head_b + (slot % BS) * i32_tok_b + is_k.select(fx.Int32(0), fx.Int32(D * 2)))
            + fx.Int64(j * 16)
        )
        data = [is_k.select(ow[e], fx.Int32(xv[e])) for e in range_constexpr(4)]
        if ok:
            _gstore(addr, data)

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_kw: fx.Int64,
        arg_kv: fx.Int64,
        arg_slot: fx.Int64,
        i32_n: fx.Int32,
        i32_row_st: fx.Int32,
        i32_slot_st: fx.Int32,
        i32_nsl: fx.Int32,
        i32_eps: fx.Int32,
        i32_cs_rows: fx.Int32,
        i64_page_b: fx.Int64,
        i32_head_b: fx.Int32,
        i32_tok_b: fx.Int32,
        stream: fx.Stream,
    ):
        heads = i32_n * S
        kernel(
            i32_n, i32_row_st, arg_x, arg_pos, arg_cs, arg_kw, arg_kv, arg_slot, i32_slot_st, i32_nsl, i32_eps,
            i32_cs_rows, i64_page_b, i32_head_b, i32_tok_b,
        ).launch(grid=(fx.Int64((heads + (HPB - 1)) // HPB), 1, 1), block=(64 * NW, 1, 1), stream=stream)  # fmt: skip

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
