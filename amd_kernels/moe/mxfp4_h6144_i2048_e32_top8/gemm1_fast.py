# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Mid-M MXFP4 gate/up tiles with an LDS activation ring and interleaved loads.

Adapted from the routed-expert GEMM1 tile in
``amd_kernels/moe/mxfp4_h5120_i2304_e48_top6/kernel.py`` (same project) for
H 6144, I 2048, MXFP4 activations x MXFP4 weights, standard SwiGLU and row-major
sorted-row outputs.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from amd_kernels.warm_up import launcher

H, I, E = 6144, 2048, 32
KT1 = H // 128


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _mfma(a, b, acc, sa, sb, b_byte, transpose=False):
    ty = T.vec(4, T.f32)
    a_byte = 0
    if transpose:
        a, b, sa, sb = b, a, sb, sa
        a_byte, b_byte = b_byte, 0
    asm = (f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {'$0' if acc is not None else '0'}, $3, $4 "
           f"op_sel:[{a_byte % 2},{b_byte % 2},0] op_sel_hi:[{a_byte // 2},{b_byte // 2},0] cbsz:4 blgp:4")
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


def _dma(rsrc, lds_addr, voff, soff):
    lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"),
                          _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))))
    fx.rocdl.raw_ptr_buffer_load_async_lds(
        rsrc, lds.result, fx.Int32(16).ir_value(), fx.Int32(voff).ir_value(),
        fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(), aux=convert_to_mlir_attr(0))


@functools.cache
def _gemm1_tile(*, pf, bm, ni, nbuf, nwv, hot):
    assert bm in (32, 64, 128) and ni in (2, 4) and nbuf >= 2
    assert nwv in (4, 8) and (nwv == 4 or bm >= 64)
    mr = bm // 16
    tn = nwv * 16 * ni
    assert I % tn == 0
    nacc = mr * ni * 2
    pitch = bm * 64
    sc_row = H // 32
    sc_chunks = sc_row // 16
    sc_slots = (bm * sc_row + 1023) // 1024
    sc_rounds = (sc_slots + nwv - 1) // nwv
    lds = max(nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0), 16)
    apipe = nbuf > 0

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // (I // tn), rb % (I // tn)
        eid_r = buffer_ops.create_buffer_resource(EIDS, max_size=False,
                                                   num_records_bytes=(rows // bm) * 4)
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
        e_raw = fx.Int32(buffer_ops.buffer_load(eid_r, mb, vec_width=1, dtype=fx.Int32, is_scalar=True))
        e_prev = fx.Int32(buffer_ops.buffer_load(eid_r, (mb > 0).select(mb - 1, mb),
                                                  vec_width=1, dtype=fx.Int32, is_scalar=True))
        e_next = fx.Int32(buffer_ops.buffer_load(eid_r, mb + 1, vec_width=1, dtype=fx.Int32,
                                                  is_scalar=True))
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))

        def run(wcm):
            col = nb * tn + wave * (16 * ni)
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=m * (H // 2))
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=m * sc_row)
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=I * H,
                                                   base_byte_offset=fx.Int64(expert) * (I * H))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * (I // 2))
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))
            tok = [fx.Int32(IDS[mb * bm + mi * 16 + l16]) & 0xFFFFFF for mi in range_constexpr(mr)]
            wd = [[(((col // 16 + j) * 2 + gu) * KT1 * 1024 + q16 * 256 + l16 * 16) // 4
                   for gu in range_constexpr(2)] for j in range_constexpr(ni)]
            swd = [((expert * (I // 16) + col // 16 + j) * (H // 4)) + q16 * 16 + l16
                   for j in range_constexpr(ni)]
            dma_src = []
            for j in range_constexpr((mr + nwv - 1) // nwv):
                d = wave + nwv * j
                dc = (d < mr).select(d, fx.Int32(mr - 1))
                t_d = fx.Int32(IDS[mb * bm + dc * 16 + l16]) & 0xFFFFFF
                dma_src.append(t_d * (H // 2) + q16 * 16)
            sc_src = []
            for q in range_constexpr(sc_rounds):
                n = (wave + nwv * q) * 64 + lane
                r = n // sc_chunks
                r = (r < bm).select(r, fx.Int32(bm - 1))
                t_r = fx.Int32(IDS[mb * bm + r]) & 0xFFFFFF
                sc_src.append(t_r * sc_row + (n % sc_chunks) * 16)

            def issue(t):
                st = base + (t % nbuf) * pitch
                for j in range_constexpr((mr + nwv - 1) // nwv):
                    d = wave + nwv * j
                    if d < mr:
                        _dma(ar, st + d * 1024, dma_src[j], t * 64)
                if const_expr(t == 0):
                    for q in range_constexpr(sc_rounds):
                        slot = q * nwv + wave
                        if const_expr((q + 1) * nwv <= sc_slots):
                            _dma(sr, base + nbuf * pitch + slot * 1024, sc_src[q], 0)
                        else:
                            if slot < sc_slots:
                                _dma(sr, base + nbuf * pitch + slot * 1024, sc_src[q], 0)
                fx.rocdl.asyncmark()

            sbv = [None]

            def load_w(k):
                bb = [[buffer_ops.buffer_load(wr, wd[j][gu], vec_width=4, dtype=fx.Int32,
                                             soffset_bytes=k * 1024, cache_modifier=wcm)
                       for gu in range_constexpr(2)] for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256)
                              for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_pieces(k):
                bb = [[None] * 2 for _ in range(ni)]
                pcs = []
                for j in range_constexpr(ni):
                    for gu in range_constexpr(2):
                        def load_b(j=j, gu=gu):
                            bb[j][gu] = buffer_ops.buffer_load(wr, wd[j][gu], vec_width=4, dtype=fx.Int32,
                                                               soffset_bytes=k * 1024, cache_modifier=wcm)
                        pcs.append(load_b)
                if const_expr(k % 2 == 0):
                    def load_sb():
                        sbv[0] = [buffer_ops.buffer_load(ws, swd[j], vec_width=1, dtype=fx.Int32,
                                                         soffset_bytes=(k // 2) * 256)
                                  for j in range_constexpr(ni)]
                    pcs.append(load_sb)

                def finish():
                    return bb, sbv[0]

                return pcs, finish

            def lds_sa(k):
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(
                    base, nbuf * pitch + (mi * 16 + l16) * sc_row + k * 4), alignment=4)) >> (q16 * 8)) & 255
                    for mi in range_constexpr(mr)]

            def lds_frag(k, mi):
                st = base + (k % nbuf) * pitch
                return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(st, mi * 1024 + lane * 16), alignment=16))

            acc = [[[None] * 2 for _ in range(ni)] for _ in range(mr)]
            for t in range_constexpr(nbuf - 1):
                issue(t)
            ring = [load_w(k) for k in range_constexpr(pf)]
            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT1 - 1))
            fx.gpu.barrier()
            nxt = lds_frag(0, 0)
            issue(nbuf - 1)
            for k in range_constexpr(KT1):
                bb, sb = ring.pop(0)
                sa = lds_sa(k)
                pcs, finish = load_pieces(k + pf) if const_expr(k + pf < KT1) else ([], None)
                gap = max(1, (mr * ni * 2) // max(len(pcs), 1))
                n_mfma = 0
                for mi in range_constexpr(mr):
                    cur = nxt
                    if const_expr(mi + 1 < mr):
                        nxt = lds_frag(k, mi + 1)
                    elif const_expr(k + 1 < KT1):
                        fx.rocdl.wait_asyncmark(min(nbuf - 2, KT1 - 2 - k))
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
                        nxt = lds_frag(k + 1, 0)
                        if const_expr(k + nbuf < KT1):
                            issue(k + nbuf)
                    for j in range_constexpr(ni):
                        for gu in range_constexpr(2):
                            if const_expr(len(pcs) > 0 and n_mfma % gap == 0):
                                pcs.pop(0)()
                            n_mfma += 1
                            acc[mi][j][gu] = _mfma(cur, bb[j][gu], acc[mi][j][gu], sa[mi], sb[j],
                                                   (k % 2) * 2 + gu, True)
                for _ in range_constexpr(len(pcs)):
                    pcs.pop(0)()
                if finish is not None:
                    ring.append(finish())

            flat = _hold([acc[mi][j][gu] for mi in range(mr) for j in range(ni) for gu in range(2)])
            vals = [Vec(v) for v in flat]
            for mi in range_constexpr(mr):
                base_i = mi * ni * 2
                for g in range_constexpr(ni // 2):
                    y = [[_swiglu(vals[base_i + (2 * g + t) * 2][v], vals[base_i + (2 * g + t) * 2 + 1][v])
                          for v in range_constexpr(4)] for t in range_constexpr(2)]
                    amax = fx.math.absf(y[0][0])
                    for t in range_constexpr(2):
                        for v in range_constexpr(4):
                            z = fx.math.absf(y[t][v])
                            amax = (amax > z).select(amax, z)
                    for sh in range_constexpr(2):
                        z = amax.shuffle_xor(16 << sh, 64)
                        amax = (amax > z).select(amax, z)
                    e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                    e = (e > 1).select(e, fx.Int32(1))
                    scale = (e << 23).bitcast(fx.Float32)
                    row = mb * bm + mi * 16 + l16
                    for t in range_constexpr(2):
                        pk = _fp4(fx.Int32(0), y[t][0], y[t][1], scale, 0)
                        pk = _fp4(pk, y[t][2], y[t][3], scale, 1)
                        c16 = col // 16 + 2 * g + t
                        buffer_ops.buffer_store(pk.to(fx.Int16), qr, row * (I // 2) + c16 * 8 + q16 * 2,
                                                offset_is_bytes=True, mask=tok[mi] < m)
                    buffer_ops.buffer_store(e.to(fx.Int8), ss, row * (I // 32) + col // 32 + g,
                                            offset_is_bytes=True, mask=(tok[mi] < m) & (q16 == 0))

        if mb * bm < nr:
            if const_expr(hot):
                if (e_prev == e_raw) | (e_next == e_raw):
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, tn, lds


def _fp4(old, a, b, scale, sel):
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
        [_raw(old), _raw(a), _raw(b), _raw(scale), _raw(fx.Int32(sel))], [], []))


def _swiglu(g, u):
    t = g * fx.Float32(-1.4426950408889634)
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw(t)))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(fx.Float32(1) + e)))
    return (g * r) * u


@functools.cache
@launcher
def compile_gemm1_fast(*, pf=3, bm=32, ni=2, nbuf=3, nwv=4, hot=True):
    tile, tn, lds = _gemm1_tile(pf=pf, bm=bm, ni=ni, nbuf=nbuf, nwv=nwv, hot=hot)
    threads = 64 * nwv
    name = (f"moe_gemm1_a4w4_fast_h6144_i2048_bm{bm}_tn{tn}_pf{pf}_r{nbuf}"
            + (f"_w{nwv}" if nwv != 4 else "") + ("_hot" if hot else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), A, AS, W, WS, Q, S,
             IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, Q: fx.Tensor, S: fx.Tensor,
               IDS: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32,
               stream: fx.Stream):
        kernel(A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows).launch(
            grid=(rows // bm * (I // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch
