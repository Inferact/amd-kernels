# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Mid-M MXFP4 down tiles with an LDS activation ring, interleaved weight loads
and a BF16 LDS store tile.

Adapted from the routed-expert GEMM2 tile in
``amd_kernels/moe/mxfp4_h5120_i2304_e48_top6/kernel.py`` (same project) for
H 6144, I 2048, MXFP4 activations x MXFP4 weights and row-major sorted rows.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from amd_kernels.warm_up import launcher
from .gemm1_fast import _hold, _lds_ptr, _mfma, _raw, _dma
from .gemm1_small import _load8

H, I, E, TOPK = 6144, 2048, 32, 8
KT2 = I // 128


@functools.cache
def _gemm2_tile(*, tn, pf, bm, nbuf, nwv, hot):
    assert tn in (128, 256, 512) and bm in (16, 32, 64, 128) and nbuf >= 2
    assert nwv in (1, 2, 4, 8)
    ni = tn // (16 * nwv)
    assert ni >= 1 and tn % (16 * nwv) == 0 and H % tn == 0
    mr = bm // 16
    pitch = bm * 128
    sc_row = I // 32
    sc_bytes = bm * sc_row
    assert sc_bytes % 1024 == 0
    sc_slots = sc_bytes // 1024
    sc_rounds = (sc_slots + nwv - 1) // nwv
    row_b = tn * 2 + 16
    lds = max(nbuf * pitch + sc_rounds * nwv * 1024, bm * row_b, 16)
    threads = 64 * nwv
    tpr = tn // 8
    assert threads % tpr == 0
    rpp = threads // tpr
    assert bm % rpp == 0
    apipe = nbuf > 0

    @flyc.jit
    def tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // (H // tn), rb % (H // tn)
        eid_r = buffer_ops.create_buffer_resource(EIDS, max_size=False,
                                                   num_records_bytes=(rows // bm) * 4)
        nr = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(NV[0]))))
        e_raw = fx.Int32(buffer_ops.buffer_load(eid_r, mb, vec_width=1, dtype=fx.Int32, is_scalar=True))
        if const_expr(hot):
            e_prev = fx.Int32(buffer_ops.buffer_load(eid_r, (mb > 0).select(mb - 1, mb),
                                                      vec_width=1, dtype=fx.Int32, is_scalar=True))
            e_next = fx.Int32(buffer_ops.buffer_load(eid_r, mb + 1, vec_width=1, dtype=fx.Int32,
                                                      is_scalar=True))
        expert = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(e_raw)))

        def run(wcm):
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * sc_row)
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I,
                                                   base_byte_offset=fx.Int64(expert) * (H * I))
            sw = buffer_ops.create_buffer_resource(WS, max_size=False, num_records_bytes=E * H * sc_row)
            out = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * TOPK * H * 2)
            wd = [((nb * (tn // 16) + wave * ni + j) * (I // 64) * 1024 + q16 * 256 + l16 * 16) // 4
                  for j in range_constexpr(ni)]
            swd = [((expert * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * (I // 256)) * 64
                   + q16 * 16 + l16 for j in range_constexpr(ni)]
            dma_src = []
            for j in range_constexpr((mr + nwv - 1) // nwv):
                d = wave + nwv * j
                dc = (d < mr).select(d, fx.Int32(mr - 1))
                dma_src.append((mb * bm + dc * 16 + l16) * I + q16 * 16)

            def issue(t):
                st = base + (t % nbuf) * pitch
                for j in range_constexpr((mr + nwv - 1) // nwv):
                    d = wave + nwv * j
                    if d < mr:
                        _dma(ar, st + d * 2048, dma_src[j], t * 128)
                        _dma(ar, st + d * 2048 + 1024, dma_src[j] + 64, t * 128)
                if const_expr(t == 0):
                    for q in range_constexpr(sc_rounds):
                        slot = q * nwv + wave
                        soff = mb * bm * sc_row + slot * 1024
                        if const_expr((q + 1) * nwv <= sc_slots):
                            _dma(sr, base + nbuf * pitch + slot * 1024, lane * 16, soff)
                        else:
                            if slot < sc_slots:
                                _dma(sr, base + nbuf * pitch + slot * 1024, lane * 16, soff)
                fx.rocdl.asyncmark()

            sbv = [None]

            def load_w(k):
                bb = [_load8(wr, wd[j], k * 2048, 256) for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
                                                     soffset_bytes=(k // 2) * 256)
                              for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_pieces(k):
                bb = [None] * ni
                pcs = []
                for j in range_constexpr(ni):
                    def load_b(j=j):
                        bb[j] = _load8(wr, wd[j], k * 2048, 256)
                    pcs.append(load_b)
                if const_expr(k % 2 == 0):
                    def load_sb():
                        sbv[0] = [buffer_ops.buffer_load(sw, swd[j], vec_width=1, dtype=fx.Int32,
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
                lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(st, mi * 2048 + lane * 16), alignment=16))
                hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(st, mi * 2048 + 1024 + lane * 16), alignment=16))
                return Vec.from_elements([lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32)

            acc = [[None] * ni for _ in range(mr)]
            for t in range_constexpr(nbuf - 1):
                issue(t)
            ring = [load_w(k) for k in range_constexpr(pf)]
            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1))
            fx.gpu.barrier()
            nxt = lds_frag(0, 0)
            issue(nbuf - 1)
            for k in range_constexpr(KT2):
                bb, sb = ring.pop(0)
                sa = lds_sa(k)
                pcs, finish = load_pieces(k + pf) if const_expr(k + pf < KT2) else ([], None)
                gap = max(1, (mr * ni) // max(len(pcs), 1))
                n_mfma = 0
                for mi in range_constexpr(mr):
                    cur = nxt
                    if const_expr(mi + 1 < mr):
                        nxt = lds_frag(k, mi + 1)
                    elif const_expr(k + 1 < KT2):
                        fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 2 - k))
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
                        nxt = lds_frag(k + 1, 0)
                        if const_expr(k + nbuf < KT2):
                            issue(k + nbuf)
                    for j in range_constexpr(ni):
                        if const_expr(len(pcs) > 0 and n_mfma % gap == 0):
                            pcs.pop(0)()
                        n_mfma += 1
                        acc[mi][j] = _mfma(cur, bb[j], acc[mi][j], sa[mi], sb[j],
                                           (k % 2) * 2 + j % 2, True)
                for _ in range_constexpr(len(pcs)):
                    pcs.pop(0)()
                if finish is not None:
                    ring.append(finish())

            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            vals = [Vec(v) for v in flat]
            epi_w = [fx.Float32(WT[mb * bm + mi * 16 + l16]) for mi in range_constexpr(mr)]
            epi_ids = [fx.Int32(IDS[mb * bm + rr * rpp + tx // tpr]) for rr in range_constexpr(bm // rpp)]
            fx.gpu.barrier()
            for mi in range_constexpr(mr):
                weight = epi_w[mi]
                for j in range_constexpr(ni):
                    v = vals[mi * ni + j]
                    lo = Vec.from_elements([v[0] * weight, v[1] * weight], fx.Float32).to(fx.BFloat16)
                    hi = Vec.from_elements([v[2] * weight, v[3] * weight], fx.Float32).to(fx.BFloat16)
                    col = wave * (16 * ni) + j * 16 + q16 * 4
                    llvm.StoreOp(
                        _raw(Vec.from_elements([lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]], fx.Int32)),
                        _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2), alignment=8)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            for rr in range_constexpr(bm // rpp):
                row = rr * rpp + tx // tpr
                packed = epi_ids[rr]
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                dst = token * TOPK + slot
                col = tx % tpr * 8
                v = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16))
                buffer_ops.buffer_store(v, out, (dst * H + nb * tn + col) // 2, mask=token < m)

        if mb * bm < nr:
            if const_expr(hot):
                if (e_prev == e_raw) | (e_next == e_raw):
                    run(0)
                else:
                    run(2)
            else:
                run(2)

    return tile, lds


@functools.cache
@launcher
def compile_gemm2_fast(*, tn=256, pf=2, bm=32, nbuf=3, nwv=4, hot=True, lds_pad=0):
    tile, lds = _gemm2_tile(tn=tn, pf=pf, bm=bm, nbuf=nbuf, nwv=nwv, hot=hot)
    lds = max(lds, lds_pad, 16)
    threads = 64 * nwv
    name = (f"moe_gemm2_a8w8_fast_h6144_i2048_bm{bm}_tn{tn}_pf{pf}_r{nbuf}"
            + (f"_w{nwv}" if nwv != 4 else "") + ("_hot" if hot else "")
            + (f"_lds{lds_pad}" if lds_pad else ""))

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor,
               IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32, rows: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tile(fx.Int32(fx.ptrtoint(smem.raw.ptr)), fx.Int32(fx.block_idx.x), A, AS, W, WS, OUT,
             IDS, WT, EIDS, NV, m, rows)

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W: fx.Tensor, WS: fx.Tensor, OUT: fx.Tensor,
               IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor, NV: fx.Tensor, m: fx.Int32,
               rows: fx.Int32, stream: fx.Stream):
        kernel(A, AS, W, WS, OUT, IDS, WT, EIDS, NV, m, rows).launch(
            grid=(rows // bm * (H // tn), 1, 1), block=(threads, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch
