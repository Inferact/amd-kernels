# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/fmha_gfx950/op_lds.py at amd-aiter 0.1.30.post2:
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""K/V staging: e4m3 pages -> bf16 MFMA operand images in LDS, converted once per workgroup and tile.

An operand image holds, per MFMA operand, the 64 lanes' 16-byte bf16 operands side by side (1 KiB), so every wave
reads its operand with one conflict-free ``ds_read_b128`` at ``lane * 16`` plus a constant. Per 64-key tile:

- K image: 16 operands 4 s + k -> lane i + 16 q holds key ``16 k + i``, dims ``32 s + 8 q ..``. Wave w builds two of
  them (step w % 4, the key blocks of strip w // 4) from global loads of 16 contiguous K bytes a lane.
- V image: 16 operands 8 j + d -> lane i + 16 q holds dim ``16 d + i`` of the eight keys ``32 j + 4 q + (0..3)`` and
  ``32 j + 16 + 4 q + (0..3)``: the keys whose scores that lane holds. V is DMA'd as e4m3 into 128 B blocks
  [8 keys][16 dims]; wave w builds its operands 2 w, 2 w + 1 from one ``ds_read_b64_tr_b8`` each.

The images are written and read with inline-asm ``ds_write_b128`` / ``ds_read_b128``: the compiler would otherwise order
every LDS access after the outstanding LDS DMAs (a ``vmcnt``), which drains the V prefetch. Readers wait ``lgkmcnt``
themselves (LDS ops complete in order and no scalar load is in flight); the writer waits ``lgkmcnt(0)`` before the
barrier that publishes them.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from amd_kernels.common import buffer_ops
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw
from flydsl.expr.typing import Vector as Vec

from .op_gemm import fp8x8_to_bf16x8
from .pipeline import (
    IMG_TILE_BYTES,
    RING,
    VF8_TILE_BYTES,
    DualwaveFp8KernelContext,
    _ds_read_tr8_b64_imm,
)


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


def _ds_write_b128(addr, vec_i32x4, imm=0):
    llvm.inline_asm(
        None,
        [_raw(fx.Int32(addr)), _raw(vec_i32x4)],
        f"ds_write_b128 $0, $1 offset:{int(imm)}",
        "v,v,~{memory}",
        has_side_effects=True,
    )


class KvStager(DualwaveFp8KernelContext):
    def __init__(self, ctx):
        super().__init__(ctx)

    def _page_rsrc(self, page, tok0):
        traits = self.traits
        # rows past the sequence end read zeros; offsets stay inside the page, so only the low bound needs the clamp
        rows = self.kv_limit_i32 - fx.Int32(tok0)
        rows = (rows < fx.Int32(0)).select(fx.Int32(0), rows)
        nrec = fx.Int64(rows * fx.Int32(traits.ROW_BYTES))
        base = self.page_base(_uniform(page))
        lo = _uniform(fx.Int32(base))
        hi = _uniform(fx.Int32(base >> fx.Int64(32)))
        base = fx.Int64(llvm.ZExtOp(T.i64, _raw(lo)).result) | (fx.Int64(hi) << fx.Int64(32))
        return buffer_ops.create_buffer_resource_from_addr(_raw(base), num_records_bytes=_raw(nrec))

    @staticmethod
    def _slot(tile):
        return (fx.Int32(tile) + RING) % RING

    # ---- V: e4m3 DMA into the transpose layout (one DMA per thread per tile) ----
    def _opw(self):
        """Image operands each wave builds per tile (16 per tile over the workgroup's waves)."""
        return 16 // self.traits.NUM_WAVES

    def dma_v(self, tile_start, tile, pages):
        traits = self.traits
        ndma = 8 // traits.NUM_WAVES
        lane = fx.Int32(self.lane)
        for d in range_constexpr(ndma):
            dma_id = fx.Int32(self.wave_id_uni) * ndma + d
            lds_addr = fx.Int32(self.lds_vf8_base) + self._slot(tile) * VF8_TILE_BYTES + dma_id * (traits.WARP_SIZE * 16)
            # 128 B blocks [8 keys][16 dims]: the keys of P's k-slots 8 q .. (q = dma_id % 4) are 4 q .. + 3 of both
            # 16-key blocks of the 32-key group (one page), so a score tile feeds PV without a lane shuffle
            m = lane % 8
            n = 4 * (dma_id % 4) + m + (m >= 4).select(fx.Int32(12), fx.Int32(0))
            off = n * traits.ROW_BYTES + traits.HEAD_DIM + (lane // 8) * 16
            hi = dma_id >= fx.Int32(traits.PAGE_SIZE // 8)
            page = hi.select(fx.Int32(pages[1]), fx.Int32(pages[0]))
            tok0 = fx.Int32(tile_start) + hi.select(fx.Int32(traits.PAGE_SIZE), fx.Int32(0))
            lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(lds_addr))
            rocdl.raw_ptr_buffer_load_lds(
                self._page_rsrc(page, tok0), lds.result, fx.Int32(16), fx.Int32(off), fx.Int32(0), fx.Int32(0), aux=0
            )

    def read_v_pair(self, tile_a):
        """Issue the tr8 reads of this wave's V operands of tiles ``tile_a``, ``tile_a + 1`` (no wait)."""
        nbands = self.traits.HEAD_DIM_V // 16
        opw = self._opw()
        lane = fx.Int32(self.lane)
        w = fx.Int32(self.wave_id_uni)
        rd_lane = (lane % 16) * 8 + (lane // 16) * (nbands * 128)
        raw = []
        for t in range_constexpr(2):
            src = fx.Int32(self.lds_vf8_base) + self._slot(fx.Int32(tile_a) + t) * VF8_TILE_BYTES + rd_lane
            for h in range_constexpr(opw):
                # operand b = 8 j + d: block (4 j + q, d)
                b = w * opw + h
                src_b = src + ((b // 8) * 4 * nbands + b % 8) * 128
                raw.append(_ds_read_tr8_b64_imm(self.v2i32_type, src_b, 0))
        return raw

    def v_chunks(self, raw, tile_a):
        """Closures converting and writing the V operands ``read_v_pair`` fetched (after the caller's wait)."""
        opw = self._opw()
        lane = fx.Int32(self.lane)
        w = fx.Int32(self.wave_id_uni)
        out = []
        for t in range(2):
            for h in range(opw):
                def c(t=t, h=h):
                    dst = fx.Int32(self.lds_vimg_base) + self._slot(fx.Int32(tile_a) + t) * IMG_TILE_BYTES + lane * 16
                    r = Vec(raw[opw * t + h])
                    _ds_write_b128(dst + (w * opw + h) * 1024, fp8x8_to_bf16x8(r[0], r[1]))
                out.append(c)
        return out

    def convert_v_pair(self, tile_a):
        """V images of tiles ``tile_a``, ``tile_a + 1`` from their e4m3 DMA slots (this wave's operands of each)."""
        raw = self.read_v_pair(tile_a)
        rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.sched_barrier(0)
        for c in self.v_chunks(raw, tile_a):
            c()

    def zero_v(self, tile):
        """Zero this wave's operands of the V image slot of ``tile`` (the pipeline's PV before the first tile)."""
        opw = self._opw()
        lane = fx.Int32(self.lane)
        w = fx.Int32(self.wave_id_uni)
        dst = fx.Int32(self.lds_vimg_base) + self._slot(tile) * IMG_TILE_BYTES + lane * 16
        zero = fx.full(4, 0, fx.Int32).ir_value()
        for h in range_constexpr(opw):
            _ds_write_b128(dst + (w * opw + h) * 1024, zero)

    # ---- K: 16 B per lane per tile, global -> registers -> bf16 image ----
    def load_k_pair(self, tile_start, pages):
        """This lane's e4m3 K bytes of its image operands for two tiles (pages: their four page ids)."""
        traits = self.traits
        opw = self._opw()
        lane = fx.Int32(self.lane)
        b0 = fx.Int32(self.wave_id_uni) * opw
        strip_hi = b0 >= fx.Int32(8)
        # wave w: strip w // 4, dims 32 (w % 4) ..; lane: key 16 (lane // 32) + lane % 16, 16 dims from
        # 16 (lane // 16 % 2)
        w = fx.Int32(self.wave_id_uni)
        off = ((lane // 32) * 16 + lane % 16) * traits.ROW_BYTES + (w % 4) * 32 + ((lane // 16) % 2) * 16
        regs = []
        for t in range_constexpr(2):
            page = strip_hi.select(fx.Int32(pages[2 * t + 1]), fx.Int32(pages[2 * t]))
            tok0 = fx.Int32(tile_start) + t * traits.BLOCK_N + strip_hi.select(fx.Int32(traits.PAGE_SIZE), fx.Int32(0))
            rsrc = self._page_rsrc(page, tok0)
            for q in range_constexpr(opw // 2):
                regs.append(buffer_ops.buffer_load(rsrc, _raw((off + 16 * q) // 4), vec_width=4, dtype=T.i32))
        return regs

    def k_chunks(self, regs, tile_a):
        """Closures converting and writing this wave's K operands of tiles ``tile_a``, ``tile_a + 1``."""
        opw = self._opw()
        lane = fx.Int32(self.lane)
        w = fx.Int32(self.wave_id_uni)
        out = []
        for t in range(2):
            for h in range(opw):
                def c(t=t, h=h):
                    # half h of the loaded dims: lane (i, 2 (lane // 16 % 2) + h) of operand 4 step + key block
                    op = 4 * (w % 4) + 2 * (w // 4) + lane // 32
                    dst = (fx.Int32(self.lds_kimg_base) + self._slot(fx.Int32(tile_a) + t) * IMG_TILE_BYTES + op * 1024
                           + (lane % 16) * 16 + ((lane // 16) % 2) * 512)
                    r = Vec(regs[t])
                    _ds_write_b128(dst, fp8x8_to_bf16x8(r[2 * h], r[2 * h + 1]), 256 * h)
                out.append(c)
        return out

    def store_k_pair(self, regs, tile_a):
        for c in self.k_chunks(regs, tile_a):
            c()

    # ---- bf16 new-token K/V (new-token tiles): operand images straight from global by LDS DMA ----
    def init_new_kv(self):
        """Per-sequence descriptors of the new tokens' bf16 K rows and of their V images (``prepare`` pass); rows
        and tiles past the sequence read zeros."""
        bn = self.traits.BLOCK_N
        stride_b = fx.Int32(self.stride_kn) * 2
        n_q = fx.Int32(self.seqlen_q_v)
        k_addr = fx.Int64(fx.ptrtoint(fx.get_iter(self.KNew))) + fx.Int64(fx.Int32(self.q_tok_base)) * fx.Int64(stride_b)
        self.knew_rsrc = buffer_ops.create_buffer_resource_from_addr(
            _raw(k_addr), num_records_bytes=_raw(fx.Int64(n_q) * fx.Int64(stride_b)))
        tile0 = fx.Int32(self.q_tok_base) // bn + fx.Int32(self.batch_idx)
        v_addr = fx.Int64(fx.ptrtoint(fx.get_iter(self.VImg))) + fx.Int64(tile0) * IMG_TILE_BYTES
        self.vimg_rsrc = buffer_ops.create_buffer_resource_from_addr(
            _raw(v_addr), num_records_bytes=_raw(fx.Int64((n_q + (bn - 1)) // bn) * IMG_TILE_BYTES))
        self.knew_stride_b = stride_b
        # this wave's K operands 2 w, 2 w + 1 = 4 step + key block: step w // 2, key blocks 2 (w % 2) and the next
        lane = fx.Int32(self.lane)
        b0 = fx.Int32(self.wave_id_uni) * self._opw()
        w = fx.Int32(self.wave_id_uni)
        self.knew_lane_off = (32 * (w % 2) + lane % 16) * stride_b + (32 * (w // 2) + (lane // 16) * 8) * 2
        self.vimg_lane_off = b0 * 1024 + lane * 16

    def _lds_ptr(self, addr):
        return llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(addr))).result

    def dma_new(self, tile_k, tile_v):
        """DMA this wave's operands of the K image of new tile ``tile_k`` and the V image of new tile ``tile_v``
        (either None) into their slots (all offsets in voffset: an LDS DMA's immediate offset moves the LDS address
        too)."""
        opw = self._opw()
        b0 = fx.Int32(self.wave_id_uni) * opw
        bn = self.traits.BLOCK_N
        if tile_k is not None:
            off = self.knew_lane_off + fx.Int32(tile_k) * bn * self.knew_stride_b
            dst = fx.Int32(self.lds_kimg_base) + self._slot(tile_k) * IMG_TILE_BYTES + b0 * 1024
            for h in range_constexpr(opw):
                rocdl.raw_ptr_buffer_load_lds(
                    self.knew_rsrc, self._lds_ptr(dst + h * 1024), fx.Int32(16),
                    fx.Int32(off + 16 * h * self.knew_stride_b), fx.Int32(0), fx.Int32(0), aux=0)
        if tile_v is not None:
            off = self.vimg_lane_off + fx.Int32(tile_v) * IMG_TILE_BYTES
            dst = fx.Int32(self.lds_vimg_base) + self._slot(tile_v) * IMG_TILE_BYTES + b0 * 1024
            for h in range_constexpr(opw):
                rocdl.raw_ptr_buffer_load_lds(
                    self.vimg_rsrc, self._lds_ptr(dst + h * 1024), fx.Int32(16), fx.Int32(off + 1024 * h), fx.Int32(0),
                    fx.Int32(0), aux=0)

    # ---- operand reads ----
    def k_base(self, tile):
        return fx.Int32(self.lds_kimg_base) + self._slot(tile) * IMG_TILE_BYTES + fx.Int32(self.lane) * 16

    def v_base(self, tile):
        return fx.Int32(self.lds_vimg_base) + self._slot(tile) * IMG_TILE_BYTES + fx.Int32(self.lane) * 16

    def read(self, base, index):
        """One operand (inline asm: a compiler-visible LDS read after a V DMA would wait for the DMA; the caller
        waits ``lgkmcnt`` itself)."""
        return llvm.inline_asm(
            T.vec(4, T.i32),
            [_raw(fx.Int32(base))],
            f"ds_read_b128 $0, $1 offset:{int(index) * 1024}",
            "=v,v,~{memory}",
            has_side_effects=True,
        )
