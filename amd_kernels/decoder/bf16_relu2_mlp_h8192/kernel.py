# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Split-K bf16 GEMM of decode rows for the ReLU² MLP (gfx950): ``up`` with the ReLU² epilogue and ``down``.

Weights are in the load-time MFMA layout (``pack.py``: a 16-row x 32-K tile is 1 KB in lane order), so every wave
weight load is one coalesced 1 KB; they are the MFMA's first operand and stream non-temporally. The rows are the
second operand: row-major bf16 (``src`` 0, lane l reads row l % 16 at K 8 (l // 16) .. +8, rows past ``rows`` load
zeros) or the packed intermediate (``src`` 1, one 1 KB tile per load). A workgroup owns ``g`` weight groups of 16
columns, all ``mt`` row tiles of its row block and 1 / ``s`` of K; its ``w`` waves split that K and are summed in
wave order through LDS. The K loop is fully unrolled with ``depth`` steps of loads in flight.

``s`` > 1: the ``s`` workgroups of a tile run on one XCD (workgroup id mod 8), store their fp32 partial tiles, take a
ticket, and the last one to arrive sums the partials in split order (its own from registers) and runs the epilogue;
the ticket counter resets itself. No output atomics, deterministic bits.

``epi`` 1: ``bf16(relu(bf16(sum))^2)`` (the stock bf16 GEMM output, then ``relu_().square_()``), stored in the
packed layout the down GEMM reads ([tiles, n / 32, 64, 8]). ``epi`` 2: bf16 row-major [rows, n].
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

LDS_MAX = 160 * 1024
NT = 0x2
CNT_STRIDE = 32  # ints between ticket counters


def _lds_ptr(addr):
    return _llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int64(addr)))


def _atomic_add(addr, v):
    """Returning scalar global add by one lane (the ticket)."""
    low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int64(addr).to(fx.Int32)))
    high = fx.Int32(fx.rocdl.readfirstlane(T.i32, (fx.Int64(addr) >> 32).to(fx.Int32)))
    pointer = (low.to(fx.Uint32).to(fx.Uint64) | (high.to(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Int64)
    inc = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(v)))
    return fx.Int32(_llvm.inline_asm(
        T.i32, [fx.as_ir_value(inc), fx.as_ir_value(pointer)], "s_atomic_add $0, $2, 0 glc\n\ts_waitcnt lgkmcnt(0)",
        "=s,0,s,~{memory}", has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT))


def _pk(a, b):
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


def _bf16_round(v):
    """fp32 -> nearest-even bf16 -> fp32 (finite inputs)."""
    u = fx.Float32(v).bitcast(fx.Int32)
    r = (u + fx.Int32(0x7FFF) + ((u >> 16) & 1)) & fx.Int32(-65536)
    return r.bitcast(fx.Float32)


def _relu2(v):
    b = _bf16_round(v)
    r = (b > fx.Float32(0)).select(b, fx.Float32(0))
    return r * r


def _mfma(a, b, c):
    return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
        Vec.make_type(4, fx.Float32), [a.bitcast(fx.BFloat16), b.bitcast(fx.BFloat16), c, 0, 0, 0]))


@functools.cache
@launcher
def compile_gemm(n: int, k: int, mt: int, mb: int, g: int, s: int, w: int, depth: int, src: int, epi: int,
                 wq: int = 0):
    """``out = rows @ W^T`` with W [n, k] packed, ``mb`` row blocks of ``mt`` tiles of 16 rows; ``wq`` 1: W is MXFP8
    (``pack.pack_mxfp8_weight``), dequantized to bf16 in registers. The launcher takes (rows, weight, weight scales,
    out, partial slab, ticket counters, row count, stream)."""
    ks = k // 32
    nb = n // 16 // g
    tiles = nb * mb
    steps = ks // (s * w)
    assert steps * s * w == ks and nb * g * 16 == n and src in (0, 1) and epi in (1, 2)
    assert wq == 0 or steps % 4 == 0
    grid = (tiles + 7) // 8 * 8 * s
    nth = 64 * w
    tw = mt * g
    lds = max(w * tw * 1024, 4096)
    assert lds + 16 <= LDS_MAX, lds
    items = tw * 64
    kso = n // 32
    name = f"{'mxfp8' if wq else 'bf16'}_relu2_mlp_gemm_n{n}_k{k}_mt{mt}_mb{mb}_g{g}_s{s}_w{w}_d{depth}_src{src}_epi{epi}"

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, lds, 16]
        flag: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[nth, 1, 1])
    def kernel(x: fx.Int64, weight: fx.Int64, wscale: fx.Int64, out: fx.Int64, pslab: fx.Int64, cnt: fx.Int64,
               rows: fx.Int32):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        big = fx.Int64(0x7FFFFFF0)
        sp = (bid // 8) % s
        tile = (bid // (8 * s)) * 8 + bid % 8
        valid = tile < tiles
        tile = valid.select(tile, fx.Int32(0))
        mbi = tile // nb
        nbi = tile % nb
        wres = buffer_ops.create_buffer_resource_from_addr(weight, num_records_bytes=n * k * (1 if wq else 2))
        if const_expr(wq):
            sres_w = buffer_ops.create_buffer_resource_from_addr(wscale, num_records_bytes=n * ks)
        if const_expr(src == 0):
            xres = buffer_ops.create_buffer_resource_from_addr(x, num_records_bytes=fx.Int64(rows) * (k * 2))
            xrow = [(mbi * mt + i) * 16 + lane % 16 for i in range_constexpr(mt)]
        else:
            xres = buffer_ops.create_buffer_resource_from_addr(x, num_records_bytes=big)
        k0 = (sp * w + wave) * steps

        wq_codes = {}

        def weights_bf16(gs, st):
            """MXFP8: the 4 K steps of a quad come from two 1 KB code tiles and one scale word per group."""
            if const_expr(st % 4 == 0):
                codes = [[Vec(buffer_ops.buffer_load(wres, (((nbi * g + j) * (ks // 2) + gs // 2 + h) * 64 + lane) * 4,
                                                     vec_width=4, dtype=fx.Int32, mask=valid, cache_modifier=NT))
                          for h in range_constexpr(2)] for j in range_constexpr(g)]
                scl = [fx.Int32(buffer_ops.buffer_load(sres_w, ((nbi * g + j) * (ks // 4) + gs // 4) * 16 + lane % 16,
                                                       vec_width=1, dtype=fx.Int32, mask=valid, cache_modifier=NT))
                       for j in range_constexpr(g)]
                wq_codes[st] = (codes, scl)
            return st - st % 4

        def dequant(quad, st):
            codes, scl = wq_codes[quad]
            e = st % 4
            out_ = []
            for j in range_constexpr(g):
                sc = ((scl[j] >> (8 * e)) & 255) << 23
                scf = sc.bitcast(fx.Float32)
                frag = codes[j][e // 2]
                dws = []
                for d in range_constexpr(2):
                    src_ = frag[(e % 2) * 2 + d]
                    for hi in range_constexpr(2):
                        v = _llvm.call_intrinsic(ir.VectorType.get([2], ir.BF16Type.get()),
                                                 "llvm.amdgcn.cvt.scalef32.pk.bf16.fp8",
                                                 [fx.as_ir_value(fx.Int32(src_)), fx.as_ir_value(scf),
                                                  fx.Boolean(bool(hi)).ir_value()], [], [])
                        dws.append(fx.Int32(_llvm.bitcast(T.i32, v)))
                out_.append(Vec.from_elements(dws, fx.Int32))
            return out_

        def issue(st):
            gs = k0 + st
            if const_expr(wq):
                av = weights_bf16(gs, st)
            else:
                av = [Vec(buffer_ops.buffer_load(wres, ((nbi * g + j) * ks + gs) * 256 + lane * 4, vec_width=4,
                                                 dtype=fx.Int32, mask=valid, cache_modifier=NT))
                      for j in range_constexpr(g)]
            if const_expr(src == 0):
                bv = [Vec(buffer_ops.buffer_load(xres, (xrow[i] * k + gs * 32 + (lane // 16) * 8) // 2, vec_width=4,
                                                 dtype=fx.Int32, mask=valid & (xrow[i] < rows)))
                      for i in range_constexpr(mt)]
            else:
                bv = [Vec(buffer_ops.buffer_load(xres, (((mbi * mt + i) * ks + gs) * 64 + lane) * 4, vec_width=4,
                                                 dtype=fx.Int32, mask=valid)) for i in range_constexpr(mt)]
            return av, bv

        acc = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(tw)]
        pend = {}
        for st in range_constexpr(min(depth, steps)):
            pend[st] = issue(st)
        for st in range_constexpr(steps):
            av, bv = pend.pop(st)
            if st + depth < steps:
                pend[st + depth] = issue(st + depth)
            if const_expr(wq):
                av = dequant(av, st)
            fx.rocdl.sched_barrier(0)
            for i in range_constexpr(mt):
                for j in range_constexpr(g):
                    acc[i * g + j] = _mfma(av[j], bv[i], acc[i * g + j])
            fx.rocdl.sched_barrier(0)

        for t in range_constexpr(tw):
            _llvm.store(fx.as_ir_value(acc[t]), _lds_ptr(lds_base + ((wave * tw + t) * 64 + lane) * 16), alignment=16)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        mine = []
        for u in range_constexpr((items + nth - 1) // nth):
            it = tx + u * nth
            ok = it < items
            itc = ok.select(it, fx.Int32(0))
            q = itc // 64
            ln = itc % 64
            tot = Vec.filled(4, 0.0, fx.Float32)
            for wv in range_constexpr(w):
                tot = tot + Vec(_llvm.load(T.vec(4, T.f32), _lds_ptr(lds_base + ((wv * tw + q) * 64 + ln) * 16),
                                           alignment=16))
            mine.append((tot, q, ln, ok & valid))

        def finish(val, q, ln, ok):
            i, j = q // g, q % g
            row = (mbi * mt + i) * 16 + ln % 16
            col = (nbi * g + j) * 16 + (ln // 16) * 4
            if const_expr(epi == 1):
                res = [_relu2(fx.Float32(val[e])) for e in range_constexpr(4)]
                pk = Vec.from_elements([_pk(res[0], res[1]), _pk(res[2], res[3])], fx.Int32)
                tout = mbi * mt + i
                dw = ((((tout * kso + col // 32) * 64 + ((col % 32) // 8) * 16 + ln % 16) * 16)
                      + ((col // 4) % 2) * 8) // 4
                ores = buffer_ops.create_buffer_resource_from_addr(out, num_records_bytes=big)
                buffer_ops.buffer_store(pk, ores, dw, mask=ok)
            else:
                pk = Vec.from_elements([_pk(val[0], val[1]), _pk(val[2], val[3])], fx.Int32)
                ores = buffer_ops.create_buffer_resource_from_addr(out, num_records_bytes=fx.Int64(rows) * (n * 2))
                buffer_ops.buffer_store(pk, ores, (row * n + col) // 2, mask=ok & (row < rows))

        if const_expr(s == 1):
            for val, q, ln, ok in mine:
                finish(val, q, ln, ok)
        else:
            sres = buffer_ops.create_buffer_resource_from_addr(pslab, num_records_bytes=big)

            def slot(qs, it):
                return (tile * s + qs) * items + it

            for u, (val, q, ln, ok) in enumerate(mine):
                buffer_ops.buffer_store(val, sres, slot(sp, tx + u * nth) * 4, mask=ok)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                caddr = cnt + fx.Int64(tile) * (CNT_STRIDE * 4)
                old = _atomic_add(caddr, valid.select(fx.Int32(1), fx.Int32(0)))
                last = (old == (s - 1)) & valid
                if last:
                    _atomic_add(caddr, -s)
                smem.flag.ptr[0] = last.select(fx.Int32(1), fx.Int32(0))
            fx.gpu.barrier()
            if fx.Int32(smem.flag.ptr[0]) == 1:
                for u, (val, q, ln, ok) in enumerate(mine):
                    parts = [Vec(buffer_ops.buffer_load(sres, slot(qs, tx + u * nth) * 4, vec_width=4,
                                                        dtype=fx.Float32, mask=ok & (sp != qs)))
                             for qs in range_constexpr(s)]
                    tot = None
                    for qs in range_constexpr(s):
                        v = Vec.from_elements([(sp == qs).select(fx.Float32(val[e]), fx.Float32(parts[qs][e]))
                                               for e in range_constexpr(4)], fx.Float32)
                        tot = v if tot is None else tot + v
                    finish(tot, q, ln, ok)

    @flyc.jit
    def launch(x: fx.Int64, weight: fx.Int64, wscale: fx.Int64, out: fx.Int64, pslab: fx.Int64, cnt: fx.Int64,
               rows: fx.Int32, stream: fx.Stream):
        kernel(x, weight, wscale, out, pslab, cnt, rows).launch(grid=(grid, 1, 1), block=(nth, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.grid = grid
    launch.slab_floats = tiles * s * items * 4
    launch.tickets = tiles
    return launch

