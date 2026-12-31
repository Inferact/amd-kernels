# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_epilog.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Epilogue: output packing and the dense / split-K partial stores."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .op_gemm import DIM_BLOCKS, ROW_BLOCKS
from .op_softmax import pack_bf16
from .pipeline import (
    DualwaveFp8KernelContext,
    _store_lse,
)


class DualwaveFp8StoreHelper(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def _packed_o(self, v4, f16=False):
        """The lane's four consecutive columns of one row as two dwords (bf16, or fp16 for split-K partials)."""
        v = [fx.Float32(Vec(v4)[i]) for i in range_constexpr(4)]
        if f16:
            # split-K partials in fp16 (3 more mantissa bits than bf16; |O| <= max |V|), saturated
            big = fx.Float32(65504.0)
            sat = [fx.maxnumf(fx.minnumf(x, big), -big) for x in v]
            pairs = [Vec.from_elements(sat[i:i + 2], fx.Float32).to(fx.Float16) for i in (0, 2)]
            return [p.bitcast(fx.Int32)[0].ir_value() for p in pairs]
        return [pack_bf16(v[i], v[i + 1]).ir_value() for i in (0, 2)]

    def store_final_o(self, v_o, q_rows, m_row=None, l_row=None):
        for b in range_constexpr(ROW_BLOCKS):
            for d in range_constexpr(DIM_BLOCKS):
                pack = Vec.from_elements(self._packed_o(v_o[ROW_BLOCKS * d + b]), fx.Int32)
                self.buffer_store_64(pack, self.global_idx_o(q_rows[b], 16 * d + 4 * self.lane_q))
            if const_expr(self.traits.RETURN_LSE):
                _store_lse(self, q_rows[b], fx.Float32(m_row[b]) * self.c_logit_scale, l_row[b],
                           q_rows[b] < self.seqlen_q_v, self.lane_q == 0)

    def _partial_bases(self, split_z, q_row):
        """Element offsets of a row's partial O, running max and row sum in the split-K workspace."""
        traits = self.traits
        o_elems = traits.HEAD_DIM_V // 2
        ml_row = (split_z * traits.NUM_HEADS_Q + self.q_head_idx) * self.seq_len_v + q_row
        rows = fx.Index(gpu.grid_dim.z) * traits.NUM_HEADS_Q * self.seq_len_v
        return ml_row * o_elems, rows * o_elems + ml_row, rows * o_elems + rows + ml_row

    def store_splitk_partial_o(self, v_o, m_row, l_row, q_rows):
        split_z = self.batch_idx * self.traits.NUM_KV_SPLITS + self.split_idx

        def one(b):
            m, l, q_row = fx.Float32(m_row[b]) * self.c_logit_scale, l_row[b], q_rows[b]
            o_base, m_at, l_at = self._partial_bases(split_z, q_row)

            @flyc.jit
            def _store():
                if q_row < self.seq_len_v:
                    for d in range_constexpr(DIM_BLOCKS):
                        self.ws_store_pair_i32(self._packed_o(v_o[ROW_BLOCKS * d + b], f16=True),
                                               o_base + 8 * d + 2 * self.lane_q)
                    if self.lane < 16:
                        self.ws_store_f32(m, m_at)
                        self.ws_store_f32(l, l_at)

            _store()

        for b in range_constexpr(ROW_BLOCKS):
            one(b)

    def store_empty_split(self):
        split_z = self.batch_idx * self.traits.NUM_KV_SPLITS + self.split_idx

        def one(b):
            q_row = self.q_start + self.wave_q_offset + 16 * b + self.lane_i

            @flyc.jit
            def _store():
                if self.max_num_tiles < self.split_t0 + 4:
                    o_base, m_at, l_at = self._partial_bases(split_z, q_row)
                    if q_row < self.seq_len_v:
                        for d in range_constexpr(DIM_BLOCKS):
                            self.ws_store_pair_i32([fx.Int32(0), fx.Int32(0)], o_base + 8 * d + 2 * self.lane_q)
                        if self.lane < 16:
                            self.ws_store_f32(fx.Float32(-1e30), m_at)
                            self.ws_store_f32(self.c_zero_f, l_at)

            _store()

        for b in range_constexpr(ROW_BLOCKS):
            one(b)
