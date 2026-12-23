# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Small/mid MXFP8 gate/up tiles for routed experts (H 6144, I 2048, E 32): direct operands,
k-wave fp32 partials through LDS, standard SwiGLU and MXFP8 quant to sorted rows.

Adapted from the same project's ``mxfp4_h6144_i768_e128_top4/shared_gemm1_a8w8.py`` and
``mxfp4_h6144_i2048_e32_top8/gemm1_small.py`` for MXFP8 routed weights and standard SwiGLU.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from amd_kernels.warm_up import launcher

H, I, E = 6144, 2048, 32


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _mfma(a, b, acc, sa, sb, b_byte, transpose=False):
    ty = T.vec(4, T.f32)
    a_byte = 0
    if transpose:
        a, b, sa, sb = b, a, sb, sa
        a_byte, b_byte = b_byte, 0
    asm = (f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {'$0' if acc is not None else '0'}, $3, $4 "
           f"op_sel:[{a_byte % 2},{b_byte % 2},0] op_sel_hi:[{a_byte // 2},{b_byte // 2},0] cbsz:0 blgp:0")
    ops = [_raw(a), _raw(b), _raw(sa), _raw(sb)]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(_raw(acc))
        cons += ",0"
    return llvm.inline_asm(ty, ops, asm, cons, has_side_effects=True)


def _hold(xs):
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(xs)) + ")>")
    cons = ",".join(["=a"] * len(xs) + [str(i) for i in range(len(xs))])
    v = llvm.inline_asm(ty, [_raw(x) for x in xs], "s_nop 7\ns_nop 7\ns_nop 7", cons, has_side_effects=True)
    return [llvm.extractvalue(T.vec(4, T.f32), v, [i]) for i in range(len(xs))]


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _swiglu(g, u):
    t = g * fx.Float32(-1.4426950408889634)
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw(t)))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(fx.Float32(1) + e)))
    return (g * r) * u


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


def _load8(rsrc, off, soff, plane=16):
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


@functools.cache
def compile_gemm1(*, kw=4, pf=3, bm=16, gu_interleave=True):
    assert kw in (1, 2, 4) and bm in (16, 32)
    nw = 4 // kw
    tn, kt, mr = nw * 32, 48 // kw, bm // 16
    wtile_stride = (H // 128) * 2048  # bytes per 16-row weight tile (H/128 K-steps)
    sntile = 2 * I // 32

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        mb, nb = rb // (I // tn), rb % (I // tn)
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
        if mb * bm < nr:
            expert = fx.Int32(EIDS[mb])
            col = nb * tn + nk * 32
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * H)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * (H // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H,
                                                   base_byte_offset=fx.Int64(expert) * (2 * I * H))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * 2 * I * (H // 32))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(mr)]
            ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
            sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            if const_expr(gu_interleave):
                wd = [[((((col // 16 + ni) * 2 + gu) * wtile_stride)
                        + kk * kt * 2048 + q16 * 256 + l16 * 16) // 4
                      for gu in range_constexpr(2)] for ni in range_constexpr(2)]
            else:
                wd = [[((gu * (I // 16) + col // 16 + ni) * wtile_stride
                        + kk * kt * 2048 + q16 * 256 + l16 * 16) // 4 for gu in range_constexpr(2)]
                      for ni in range_constexpr(2)]
            swd = [((expert * sntile + gu * (I // 32) + col // 32) * (H // 256) * 64
                    + kk * (kt // 2) * 64 + q16 * 16 + l16) for gu in range_constexpr(2)]

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32,
                                                       soffset_bytes=k * 4)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(mr)]
                bb = [[_load8(wr, wd[ni][gu], k * 2048, 256)
                       for gu in range_constexpr(2)] for ni in range_constexpr(2)]
                sb = [buffer_ops.buffer_load(ws, swd[gu], vec_width=1, dtype=fx.Int32,
                                             soffset_bytes=(k // 2) * 256) for gu in range_constexpr(2)]
                return aa, sa, bb, sb

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma(aa[mi], bb[ni][gu], acc[mi][ni][gu],
                                                    sa[mi], sb[gu], (k % 2) * 2 + ni, True)
            flat = _hold([acc[mi][ni][gu] for mi in range(mr) for ni in range(2) for gu in range(2)])
            if const_expr(kw > 1):
                for j in range_constexpr(mr * 4):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * mr * 4 + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, kw):
                    for j in range_constexpr(mr * 4):
                        other = Vec(llvm.load(T.vec(4, T.f32),
                                              _lds_ptr(base, (((nk + k * nw) * mr * 4 + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                for mi in range_constexpr(mr):
                    y = [[_swiglu(fx.Float32(vals[mi * 4 + ni * 2][v]), fx.Float32(vals[mi * 4 + ni * 2 + 1][v]))
                          for v in range_constexpr(4)] for ni in range_constexpr(2)]
                    amax = fx.math.absf(y[0][0])
                    for ni in range_constexpr(2):
                        for v in range_constexpr(4):
                            z = fx.math.absf(y[ni][v])
                            amax = (amax > z).select(amax, z)
                    for sh in range_constexpr(2):
                        z = amax.shuffle_xor(16 << sh, 64)
                        amax = (amax > z).select(amax, z)
                    e = _e8m0(amax)
                    scale = (e << 23).bitcast(fx.Float32)
                    row = mb * bm + mi * 16 + l16
                    for ni in range_constexpr(2):
                        pk = _fp8(fx.Int32(0), y[ni][0], y[ni][1], scale, False)
                        pk = _fp8(pk, y[ni][2], y[ni][3], scale, True)
                        off = row * I + col + ni * 16 + q16 * 4
                        buffer_ops.buffer_store(pk, qr, off // 4, mask=tok[mi] < m)
                    buffer_ops.buffer_store(e.to(fx.Int8), ss, row * (I // 32) + col // 32,
                                            offset_is_bytes=True, mask=(tok[mi] < m) & (q16 == 0))
    return routed_tile


@functools.cache
@launcher
def compile_gemm1_launch(*, kw=4, pf=3, bm=16, gu_interleave=True):
    routed_tile = compile_gemm1(kw=kw, pf=pf, bm=bm, gu_interleave=gu_interleave)
    name = (f"moe_gemm1_a8w8_swiglu_quant_h6144_i2048_e32_bm{bm}_kw{kw}_pf{pf}"
            + ("_gui" if gu_interleave else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, 4 * (bm // 16) * 4 * 64 * 16, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               m: fx.Int32, rows: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        routed_tile(base, fx.Int32(fx.block_idx.x), A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor,
               m: fx.Int32, rows: fx.Int32, stream: fx.Stream):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows).launch(
            grid=(rows // bm * (I // (4 // kw * 32)), 1, 1), block=(256, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch
