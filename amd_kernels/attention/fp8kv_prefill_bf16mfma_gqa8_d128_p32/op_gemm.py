# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_gemm.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""The two GEMMs on BF16 MFMAs: QK^T (bf16 Q x K dequantized from e4m3) and PV (bf16 P x V dequantized from e4m3).

e4m3 -> bf16 is exact (``v_cvt_scalef32_pk_bf16_fp8`` with a unit scale); the per-tensor descales act on the fp32
logits and the fp32 output.
"""

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .pipeline import (
    DualwaveFp8KernelContext,
    _anchor_v_o,
)


MFMA_MASK = 0x008
# Operand reads issued ahead of their MFMA: deeper costs registers (spills) and gains nothing measurable.
LOOK = 2
DS_READ_MASK = 0x100


def _cat(a, b, n):
    return Vec(a).shuffle(Vec(b), list(range(2 * n)))


def fp8x8_to_bf16x8(w0, w1):
    """Two dwords of e4m3 (bytes in order) -> eight bf16 as four dwords (byte k -> bf16 k), exact."""
    one = as_mlir_value(fx.Float32(1.0).ir_value())
    parts = []
    for w in (w0, w1):
        wd = as_mlir_value(fx.Int32(w).ir_value())
        for hi in (False, True):
            parts.append(Vec(rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), wd, one, hi)))
    return _cat(_cat(parts[0], parts[1], 2), _cat(parts[2], parts[3], 2), 4).bitcast(fx.Int32).ir_value()


ROW_BLOCKS = 2  # a wave's 32 query rows, in blocks of 16
KEY_BLOCKS = 4  # a tile's 64 keys
DIM_STEPS = 4  # the 128 dims of a score, in steps of 32
KEY_GROUPS = 2  # a tile's 64 keys in PV, in groups of 32
DIM_BLOCKS = 8  # O's 128 dims


def mfma_bf16(a_i32x4, b_i32x4, c_v4):
    """D += A B on 16x16x32: lane (i, q) = i + 16 q holds A[i][8 q ..], B[8 q ..][i] and D[4 q ..][i]."""
    return rocdl.mfma_f32_16x16x32_bf16(
        T.vec(4, T.f32),
        [
            as_mlir_value(Vec(a_i32x4).bitcast(fx.BFloat16).ir_value()),
            as_mlir_value(Vec(b_i32x4).bitcast(fx.BFloat16).ir_value()),
            as_mlir_value(c_v4),
            0,
            0,
            0,
        ],
    )


def _snake(i):
    """The row blocks, back and forth: consecutive matrix ops then share an operand (its register read is skipped)."""
    return range(ROW_BLOCKS) if i % 2 == 0 else range(ROW_BLOCKS - 1, -1, -1)


class DualwaveFp8GemmHelper(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def load_q_bf16(self):
        """This lane's bf16 Q operands ``[step][row block]``: dims ``32 step + 8 q ..`` of query row ``q_rows[b]``."""
        return [
            [self.buffer_load_128(self.global_idx_q(self.ctx_ref.q_rows[b], 32 * s + 8 * self.lane_q) * 2)
             for b in range_constexpr(ROW_BLOCKS)]
            for s in range_constexpr(DIM_STEPS)
        ]

    def _pipelined(self, reads, steps, look, chunks=()):
        """Operand read i + look is issued before the matrix ops of read i (``steps[i]``, one per row block), which wait
        for read i only (LDS reads complete in order). ``chunks`` (``(cycles, VALU closure)``) are spread evenly by
        cycles, in order."""
        n, per = len(reads), ROW_BLOCKS
        vals = [None] * n
        after = [[] for _ in range(n * per)]
        total, done = sum(c for c, _ in chunks), 0
        for cost, c in chunks:
            after[min(n * per - 1, (2 * done + cost) * n * per // (2 * total))].append(c)
            done += cost
        for i in range_constexpr(min(look, n)):
            vals[i] = reads[i]()
        for i in range_constexpr(n):
            if const_expr(i + look < n):
                vals[i + look] = reads[i + look]()
            rocdl.s_waitcnt(lgkmcnt=min(n - 1, i + look) - i)
            for r in range_constexpr(per):
                rocdl.sched_barrier(0)
                steps[i][r](vals[i])
                for c in after[i * per + r]:
                    c()

    def _qk_ops(self, base, stager, q_ops, v_s, reads, steps):
        """S^T[key block, row block]: K image operand ``4 step + key block`` against Q."""
        for s in range_constexpr(DIM_STEPS):
            for k in range_constexpr(KEY_BLOCKS):
                reads.append(lambda i=KEY_BLOCKS * s + k: stager.read(base, i))
                pair = []
                for b in _snake(k):

                    def step(k_op, t=ROW_BLOCKS * k + b, q=q_ops[s][b]):
                        v_s[t] = mfma_bf16(k_op, q, v_s[t])

                    pair.append(step)
                steps.append(pair)

    def _pv_ops(self, base, stager, p_ops, v_o, reads, steps):
        """O^T[dim block, row block]: V image operand ``8 key group + dim block`` against P."""
        for j in range_constexpr(KEY_GROUPS):
            for d in range_constexpr(DIM_BLOCKS):
                reads.append(lambda i=DIM_BLOCKS * j + d: stager.read(base, i))
                pair = []
                for b in _snake(d):

                    def step(v_op, t=ROW_BLOCKS * d + b, p=p_ops[ROW_BLOCKS * j + b]):
                        v_o[t] = mfma_bf16(v_op, p, v_o[t])

                    pair.append(step)
                steps.append(pair)

    def stream(self, p_ops, stager, v_tile, k_tile, q_ops, v_o, chunks=(), look=LOOK):
        """O += P V of tile ``v_tile`` and S^T of tile ``k_tile`` (either may be None), one pipelined MFMA stream
        with the VALU ``chunks`` (``(cycles, closure)``) spread between the MFMAs."""
        pr, ps, qr, qs = [], [], [], []
        v_s = [self.c_zero_v4f32] * (KEY_BLOCKS * ROW_BLOCKS)
        if v_tile is not None:
            v_o = list(_anchor_v_o(v_o))
            self._pv_ops(stager.v_base(v_tile), stager, p_ops, v_o, pr, ps)
        if k_tile is not None:
            self._qk_ops(stager.k_base(k_tile), stager, q_ops, v_s, qr, qs)
        # PV first: P(t-1) and the softmax input die before the S(t+1) accumulators are live (registers)
        reads, steps = pr + qr, ps + qs
        self._pipelined(reads, steps, look, chunks)
        return v_o, v_s
