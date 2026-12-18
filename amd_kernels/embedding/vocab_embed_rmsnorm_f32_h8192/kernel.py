# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""fp32 vocabulary row lookup + the first block's input RMSNorm, one workgroup per token.

Thread t owns columns [8 (t + 256 p), 8 (t + 256 p) + 8) for p in 0..3: two 16 B fp32 loads and one 16 B bf16 store
per pack. The row is read from ``peers[id // shard_vocab]`` (one pointer: a replicated table; ``ranks`` pointers:
IPC-mapped shards read over xGMI). The four wave sums of squares are added in wave order through LDS.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, as_ir_value
from flydsl.expr.typing import Vector as Vec

H = 8192
THREADS = 256
PACKS = H // (8 * THREADS)
WAVES = THREADS // 64
ROW_B = H * 4


def _bits(x):
    return fx.Float32(x).bitcast(fx.Int32)


def _dpp_f(v, ctrl, row_mask=0xF, old=None):
    o = _llvm.mlir_undef(T.i32) if old is None else fx.as_ir_value(_bits(old))
    r = _rocdl_ops.update_dpp(T.i32, o, fx.as_ir_value(_bits(v)), ctrl, row_mask, 0xF, True)
    return fx.Int32(r).bitcast(fx.Float32)


def _wave_sum_lane63(acc):
    for sh in (8, 4, 2, 1):
        acc = acc + _dpp_f(acc, 0x110 + sh)
    acc = _dpp_f(acc, 0x142, row_mask=0xA, old=acc) + acc
    return acc + _dpp_f(acc, 0x143)


def _pk_bf16(a, b):
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


def _rsq(x):
    return fx.Float32(_rocdl_ops.rsq(T.f32, as_ir_value(x)))


@functools.cache
def compile_vocab_embed_rmsnorm(id_bits: int, ranks: int):
    assert id_bits in (32, 64) and ranks in (1, 8)
    name = f"vocab_embed_rmsnorm_f32_h8192_i{id_bits}_ranks{ranks}"

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, WAVES, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(arg_ids: fx.Int64, arg_peers: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64, arg_out: fx.Int64,
               shard_vocab: fx.Int32, i32_eps: fx.Int32):
        tx, row = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        idr = buffer_ops.create_buffer_resource_from_addr(arg_ids, num_records_bytes=(row + 1) * (id_bits // 8))
        if const_expr(id_bits == 32):
            tok = fx.Int32(buffer_ops.buffer_load(idr, row, vec_width=1, dtype=fx.Int32, is_scalar=True))
            valid = (tok >= 0) & (tok < shard_vocab * ranks)
        else:
            tok = fx.Int32(buffer_ops.buffer_load(idr, row * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
            hi = fx.Int32(buffer_ops.buffer_load(idr, row * 2 + 1, vec_width=1, dtype=fx.Int32, is_scalar=True))
            valid = (tok >= 0) & (tok < shard_vocab * ranks) & (hi == 0)
        tok = valid.select(tok, fx.Int32(0))
        if const_expr(ranks == 1):
            base = arg_peers
            local = tok
        else:
            pr = buffer_ops.create_buffer_resource_from_addr(arg_peers, num_records_bytes=ranks * 8)
            owner = tok // shard_vocab
            local = tok - owner * shard_vocab
            pv = Vec(buffer_ops.buffer_load(pr, owner * 2, vec_width=2, dtype=fx.Int32))
            base = (fx.Int64(fx.Int32(pv[0])) & fx.Int64(0xFFFFFFFF)) | (fx.Int64(fx.Int32(pv[1])) << 32)
        src = buffer_ops.create_buffer_resource_from_addr(base + fx.Int64(local) * ROW_B, num_records_bytes=ROW_B)
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=ROW_B)
        off = [(tx + THREADS * p) * 8 for p in range(PACKS)]
        x = []
        for p in range_constexpr(PACKS):
            lo = Vec(buffer_ops.buffer_load(src, off[p], vec_width=4, dtype=fx.Float32, mask=valid))
            hi = Vec(buffer_ops.buffer_load(src, off[p] + 4, vec_width=4, dtype=fx.Float32, mask=valid))
            x.append([fx.Float32(lo[k]) for k in range(4)] + [fx.Float32(hi[k]) for k in range(4)])
        w = []
        for p in range_constexpr(PACKS):
            lo = Vec(buffer_ops.buffer_load(wr, off[p], vec_width=4, dtype=fx.Float32))
            hi = Vec(buffer_ops.buffer_load(wr, off[p] + 4, vec_width=4, dtype=fx.Float32))
            w.append([fx.Float32(lo[k]) for k in range(4)] + [fx.Float32(hi[k]) for k in range(4)])
        rr = buffer_ops.create_buffer_resource_from_addr(arg_res + fx.Int64(row) * ROW_B, num_records_bytes=ROW_B)
        sq = fx.Float32(0.0)
        for p in range_constexpr(PACKS):
            buffer_ops.buffer_store(Vec.from_elements(x[p][:4], fx.Float32), rr, off[p])
            buffer_ops.buffer_store(Vec.from_elements(x[p][4:], fx.Float32), rr, off[p] + 4)
            for v in x[p]:
                sq = fx.math.fma(v, v, sq)
        s = _wave_sum_lane63(sq)
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        part = smem.part.ptr
        if tx % 64 == 63:
            part[wave] = s
        fx.gpu.barrier()
        tot = (part[0] + part[1]) + (part[2] + part[3])
        r = _rsq(tot * fx.Float32(1.0 / H) + i32_eps.bitcast(fx.Float32))
        orow = buffer_ops.create_buffer_resource_from_addr(arg_out + fx.Int64(row) * (H * 2), num_records_bytes=H * 2)
        for p in range_constexpr(PACKS):
            y = [(x[p][k] * r) * w[p][k] for k in range(8)]
            buffer_ops.buffer_store(Vec.from_elements([_pk_bf16(y[2 * i], y[2 * i + 1]) for i in range_constexpr(4)],
                                                      fx.Int32), orow, off[p] // 2)

    @flyc.jit
    def launch(i32_m: fx.Int32, arg_ids: fx.Int64, arg_peers: fx.Int64, arg_w: fx.Int64, arg_res: fx.Int64,
               arg_out: fx.Int64, shard_vocab: fx.Int32, i32_eps: fx.Int32, stream: fx.Stream):
        kernel(arg_ids, arg_peers, arg_w, arg_res, arg_out, shard_vocab, i32_eps).launch(
            grid=(fx.Int64(i32_m), 1, 1), block=(THREADS, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
