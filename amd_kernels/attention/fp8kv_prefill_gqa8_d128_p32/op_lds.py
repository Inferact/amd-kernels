# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_lds.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""LDS data movement: Q load, K/V global->LDS, LDS->VGPR."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from amd_kernels.common import buffer_ops
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.expr.typing import Vector as Vec

from .pipeline import (
    DualwaveFp8KernelContext,
    _ds_read_tr8_b64_imm,
)


class DualwaveFp8QLoader(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def stage_q_to_lds(self):
        traits = self.traits
        chunks_per_row = traits.HEAD_DIM // 16  # 16-byte DMA chunks per Q row
        total_chunks = (traits.BLOCK_M * traits.HEAD_DIM) // 16
        for p in range_constexpr(total_chunks // traits.BLOCK_SIZE):
            c = self.tid + (p * traits.BLOCK_SIZE)
            row = c // chunks_per_row
            dchunk = c % chunks_per_row
            src_elem = self.q_gmem_elem_offset + row * self.stride_q_n_v + dchunk * 16
            lds_addr = self.lds_q_base_idx + c * 16
            self.buffer_load_lds_128(self.q_div, lds_addr, src_elem, 0)


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


class DualwaveFp8KvGmemToLdsLoader(DualwaveFp8KernelContext):
    """K/V tiles from the paged cache into LDS.

    A cache token row is 256 bytes, K then V; a 64-key tile spans two 32-token pages
    (``pages`` = their two ids). Each page gets a buffer descriptor whose size stops at the
    sequence end, so rows past it read zeros. A K line (one wave's eight rows) takes two
    DMAs, the first page's four rows from lanes 0-31 at the line start and the second
    page's from lanes 0-31 at +512 B; lanes 32-63 read out of range and write zeros past
    the rows (the first DMA's land before the second's, both in issue order), which the
    1.5x K line stride leaves room for. No VALU per tile.
    """

    def __init__(self, ctx):
        super().__init__(ctx)

    def _page_rsrc(self, page, tok0):
        traits = self.traits
        # offsets stay inside the page, so only the low bound needs the clamp (scalar s_max)
        rows = self.seqlen_kv_i32 - fx.Int32(tok0)
        rows = (rows < fx.Int32(0)).select(fx.Int32(0), rows)
        nrec = fx.Int64(rows * fx.Int32(traits.ROW_BYTES))
        base = self.page_base(_uniform(page))
        lo = _uniform(fx.Int32(base))
        hi = _uniform(fx.Int32(base >> fx.Int64(32)))
        base = fx.Int64(llvm.ZExtOp(T.i64, _raw(lo)).result) | (fx.Int64(hi) << fx.Int64(32))
        return buffer_ops.create_buffer_resource_from_addr(_raw(base), num_records_bytes=_raw(nrec))

    def _dma(self, rsrc, lds_byte_addr, voff):
        lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(lds_byte_addr)))
        rocdl.raw_ptr_buffer_load_lds(
            rsrc, lds.result, fx.Int32(16), fx.Int32(voff), fx.Int32(0), fx.Int32(0), aux=0
        )

    def load_k(self, tile_start, buf_id, pages):
        traits = self.traits
        eb = traits.ELEM_BYTES
        assert self.NUM_DMA_K == 1 and traits.K_BAND_CHUNK[0] == 128
        k_lds_byte_base = self.lds_kv_base_idx + self.k_buf_base(buf_id) * eb
        line_base = k_lds_byte_base + self.wave_id_uni * (traits.K_BAND_LINE_STRIDE[0] * eb)
        lane = fx.Int32(self.lane_in_warp)
        row = (lane // 8) * traits.NUM_WAVES + fx.Int32(self.wave_id)
        off = row * traits.ROW_BYTES + (lane % 8) * traits.VEC_KV
        off = (lane < fx.Int32(traits.WARP_SIZE // 2)).select(off, fx.Int32(0x40000000))
        rs_lo = self._page_rsrc(pages[0], tile_start)
        rs_hi = self._page_rsrc(pages[1], fx.Int32(tile_start) + traits.PAGE_SIZE)
        self._dma(rs_lo, line_base, off)
        self._dma(rs_hi, line_base + 4 * traits.K_BAND_CHUNK[0], off)

    def load_v(self, tile_start, buf_id, pages):
        traits = self.traits
        nbands = traits.HEAD_DIM_V // 16
        v_tile_bytes = (traits.BLOCK_N // 8) * nbands * 128
        buf_off = buf_id * v_tile_bytes
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        per_dma = traits.WARP_SIZE * traits.VEC_KV * traits.ELEM_BYTES
        num_dma = (traits.BLOCK_N * nbands * 16) // per_dma
        assert num_dma == traits.NUM_WAVES and 8 * nbands == traits.WARP_SIZE
        dma_id = self.wave_id_uni
        lds_addr = aligned_base + buf_off + dma_id * per_dma
        lane = fx.Int32(self.lane)
        dest_n = fx.Int32(self.wave_id) * 8 + lane % 8
        w16 = dest_n % 16
        c_add = (w16 >= 4) & (w16 < 8)
        c_sub = (w16 >= 8) & (w16 < 12)
        n = (
            dest_n
            + c_add.select(fx.Int32(4), fx.Int32(0))
            - c_sub.select(fx.Int32(4), fx.Int32(0))
        )
        off = (n % traits.PAGE_SIZE) * traits.ROW_BYTES + traits.HEAD_DIM + (lane // 8) * 16
        # a wave's eight rows stay inside one 16-row group, so inside one page
        hi_wave = fx.Int32(dma_id) >= fx.Int32(traits.PAGE_SIZE // 8)
        page = hi_wave.select(fx.Int32(pages[1]), fx.Int32(pages[0]))
        tok0 = fx.Int32(tile_start) + hi_wave.select(fx.Int32(traits.PAGE_SIZE), fx.Int32(0))
        self._dma(self._page_rsrc(page, tok0), lds_addr, off)


class DualwaveFp8KvLdsToVgprLoader(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def load_k(self, buf_id):
        # Read K in the wide 32x32x64 QK operand layout (32 contiguous head-dim/lane,
        # two N-strips, two head-dim halves).
        traits = self.traits
        k_base = self.k_buf_base(buf_id)
        d_base = self.lane_div_32 * 32
        n_lo = self.lane_mod_32
        n_hi = self.lane_mod_32 + 32

        rows_per_line = traits.NUM_WAVES

        def _read_strip(key):
            out = []
            for ws in range_constexpr(traits.HEAD_DIM // 64):
                b = traits.K_WS_BAND[ws]
                line = (key % rows_per_line) * traits.K_BAND_LINE_STRIDE[b]
                row = line + (key // rows_per_line) * traits.K_BAND_CHUNK[b]
                addr = (
                    k_base + traits.K_BAND_BASE[b] + row + traits.K_WS_OFF[ws] + d_base
                )
                out.append(self.read_i32x8_lds(self.lds.kv.ptr, addr))
            return out

        return (_read_strip(n_lo), _read_strip(n_hi))

    def load_v(self, buf_id):
        return self._load_v_fp8_block(buf_id)

    def _load_v_fp8_block(self, buf_id):
        traits = self.traits
        v_tile_bytes = (traits.BLOCK_N // 8) * (traits.HEAD_DIM_V // 16) * 128
        buf_off = buf_id * v_tile_bytes
        nbands = traits.HEAD_DIM_V // 16
        rh = (self.lane % 32) // 16
        l16 = self.lane % 16
        lane_hi = self.lane // 32
        aligned_base = ((self.lds_vt_base_idx + 127) // 128) * 128
        base = fx.Int32(
            aligned_base + buf_off + rh * 128 + l16 * 8 + lane_hi * (nbands * 128)
        )

        def _tr8(imm):
            r = _ds_read_tr8_b64_imm(self.v2i32_type, base, imm)
            return Vec(r).bitcast(fx.Int64)[0].ir_value()

        packs = [[None] * traits.D_CHUNKS for _ in range(4)]
        for dc in range_constexpr(traits.D_CHUNKS):
            for ks in range_constexpr(4):
                imm0 = (2 * ks * nbands + dc * 2) * 128
                packs[ks][dc] = _tr8(imm0)
        return packs
