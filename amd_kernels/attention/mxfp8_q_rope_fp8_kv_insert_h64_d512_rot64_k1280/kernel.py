# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The query projection with its RoPE + e4m3 epilogue and the KV RoPE + e4m3 cache insert, one launch (gfx950).

``gemm/mxfp8_common``'s persistent 4-wave MXFP8 GEMM (its pipeline, tile walk and LDS transpose, unchanged) for
W [32768, 1280]; the output leaves the LDS transpose as e4m3 codes of ``bf16(acc) * q_scale_inv`` (clamped to +-448)
except the RoPE columns 448..511 of each 512-column head: their quadrant (64 or 32 columns, a whole quadrant either
way) goes as its bf16 values to the side buffer ``[rows, 64, 64]``. The K loop's epilogue reads nothing from memory,
so its hand-written ``vmcnt`` counts hold. After its last tile (the pipeline drained) each workgroup waits for its
own side-buffer stores, applies GPT-J RoPE + e4m3 to its tiles' RoPE columns (re-read past L1) and inserts its share
of the KV rows, with the arithmetic of ``rope_fp8_kv_insert_h64_d512_rot64``: no tail launch follows, and the bytes
are those of the bf16 GEMM followed by that kernel.

Unlike that kernel it leaves MODE.FP16_OVFL clear: with the bit set, the scaled MFMA reads an e4m3 NaN code as zero,
so a padding row of uninitialized (0xFF) codes would come out as e4m3 zeros instead of the chain's NaN -> -448. The
clamp to +-448 before every conversion makes the bit moot for the conversions.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops as _buffer_ops
from amd_kernels.gemm.mxfp8_common.mxfp8_gemm_4wave import (
    BLOCK_K,
    PARENT_M,
    PARENT_N,
    G2SLoaderAsm,
    MfmaRowStationary,
    S2RLoader,
    ScaleGatherLDS,
    ScaleLoaderLDS,
    StoreCLds,
    _Buf,
    _LDS_BUF_BYTES,
    _N_WAVES,
    _PACK,
    _SCALE_A_REGION,
    _SCALE_B_REGION,
    _SCALE_SLOTS,
    _SCALE_SLOT_BYTES,
    _ceildiv,
    _divmod_nonneg,
    _g2s_thunks,
    _global_swizzle,
    _lds_ptr_t,
    _min,
    _riffle,
    _s2r_thunks,
    _xcd_swizzle,
    wait_barrier,
)
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import T as _T
from flydsl.expr.typing import Vector as Vec

H = 64  # query heads
D = 512  # head dim
ROT = 64  # RoPE dims, the last 64 of a head
N = H * D
K = 1280
F448 = 448.0
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}


def _maxnum(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _minnum(a, b):
    return fx.Float32(_arith.MinNumFOp(fx.as_ir_value(a), fx.as_ir_value(b)).result)


def _unpack8(v):
    out = []
    for i in range(4):
        w = fx.Int32(v[i])
        out += [(w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)]
    return out


def _cvt_pk_fp8(old, a, b, hi: bool):
    """Two fp32 -> e4m3 bytes (v_cvt_scalef32_pk_fp8_f32, scale 1) into the low or high half of ``old``."""
    v2i16 = _ir.VectorType.get([2], _ir.IntegerType.get_signless(16))
    res = _llvm.call_intrinsic(
        v2i16,
        "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [
            _llvm.bitcast(v2i16, fx.as_ir_value(old)),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(fx.Float32(1.0)),
            fx.Boolean(hi).ir_value(),
        ],
        [],
        [],
    )
    return fx.Int32(_llvm.bitcast(T.i32, res))


def _codes(y):
    """Eight fp32 -> two dwords of e4m3 bytes."""
    lo = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), y[0], y[1], False), y[2], y[3], True)
    hi = _cvt_pk_fp8(_cvt_pk_fp8(fx.Int32(0), y[4], y[5], False), y[6], y[7], True)
    return [lo, hi]


def _clamp_scaled(x, mul):
    lim = fx.Float32(F448)
    return [_minnum(_maxnum(v * mul, -lim), lim) for v in x]


def _rope8(x, cv, sv, rope=None):
    """GPT-J RoPE of a lane's 8 values (pairs 2 i, 2 i + 1) by ``cv`` / ``sv`` (4 cos, 4 sin); with ``rope``, only
    where it holds (else the values as they are)."""
    y = []
    for i in range(4):
        e, o = x[2 * i], x[2 * i + 1]
        re, ro = fx.math.fma(e, cv[i], -(o * sv[i])), fx.math.fma(o, cv[i], e * sv[i])
        y += [re, ro] if rope is None else [rope.select(re, e), rope.select(ro, o)]
    return y


def _rope_tile(side_rsrc, q_rsrc, pos_rsrc, cs_rsrc, qsi, row0, head, r_sub, jl, passes):
    """A workgroup: the RoPE + e4m3 of head ``head``'s RoPE columns of rows row0 .. row0 + 32 passes from the side
    buffer into the codes (8 lanes a row, 32 rows a pass; all loads of a phase go out before the first use)."""
    rows = [row0 + p * 32 + r_sub for p in range(passes)]
    xs = [Vec(_buffer_ops.buffer_load(side_rsrc, (r * H + head) * (ROT // 2) + jl * 4, vec_width=4, dtype=fx.Int32,
                                      cache_modifier=1)) for r in rows]  # fmt: skip
    ps = [fx.Int32(_buffer_ops.buffer_load(pos_rsrc, r * 2, vec_width=1, dtype=fx.Int32)) for r in rows]
    cvs = [Vec(_buffer_ops.buffer_load(cs_rsrc, p * ROT + jl * 4, vec_width=4, dtype=T.f32)) for p in ps]
    svs = [Vec(_buffer_ops.buffer_load(cs_rsrc, p * ROT + 32 + jl * 4, vec_width=4, dtype=T.f32)) for p in ps]
    for r, x, cv, sv in zip(rows, xs, cvs, svs):
        y = _clamp_scaled(_rope8(_unpack8(x), cv, sv), qsi)
        _buffer_ops.buffer_store(Vec.from_elements(_codes(y), fx.Int32), q_rsrc, r * N + head * D + (D - ROT) + jl * 8,
                                 offset_is_bytes=True)  # fmt: skip


def _kv_insert_row(r, lane, arg_kv, arg_pos, arg_cs, arg_slot, arg_cache, arg_ks, i32_cs_rows, i32_n, i32_nsl,
                   i64_page_b, block_size):  # fmt: skip
    """One wave: KV row ``r`` (wave-uniform) RoPE'd, divided by the KV scale, e4m3 into its cache slot."""
    xr = _buffer_ops.create_buffer_resource_from_addr(arg_kv + fx.Int64(r) * (D * 2), num_records_bytes=D * 2)
    x = _unpack8(Vec(_buffer_ops.buffer_load(xr, lane * 4, vec_width=4, dtype=fx.Int32)))
    pos_r = _buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
    pos = fx.Int32(_buffer_ops.buffer_load(pos_r, r * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
    cs_r = _buffer_ops.create_buffer_resource_from_addr(arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 4))
    jl = lane % 8
    cv = Vec(_buffer_ops.buffer_load(cs_r, pos * ROT + jl * 4, vec_width=4, dtype=T.f32))
    sv = Vec(_buffer_ops.buffer_load(cs_r, pos * ROT + 32 + jl * 4, vec_width=4, dtype=T.f32))
    ks_r = _buffer_ops.create_buffer_resource_from_addr(arg_ks, num_records_bytes=4)
    ks = fx.Int32(_buffer_ops.buffer_load(ks_r, 0, vec_width=1, dtype=fx.Int32, is_scalar=True)).bitcast(fx.Float32)
    y = _clamp_scaled(_rope8(x, cv, sv, lane >= 56), fx.Float32(1.0) / ks)
    codes = Vec.from_elements(_codes(y), fx.Int32)
    sl_r = _buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=fx.Int64(i32_n) * 8)
    slot = fx.Int32(_buffer_ops.buffer_load(sl_r, r * 2, vec_width=1, dtype=fx.Int32, is_scalar=True))
    rec = fx.Int64(arg_cache) + fx.Int64(slot // block_size) * i64_page_b + fx.Int64(slot % block_size) * D
    cr = _buffer_ops.create_buffer_resource_from_addr(rec, num_records_bytes=D)
    _buffer_ops.buffer_store(codes, cr, lane * 2, mask=(slot >= 0) & (r < i32_nsl))


class KvRowEarly:
    """``_kv_insert_row`` for the one row ``r`` of a wave of a ``one_round`` launch (KV rows <= 4 x workgroups): the
    row, position and slot loads go out in step K - 2, the cos / sin loads in step K - 1 (vector loads only: a scalar
    load's lgkmcnt would hold up those steps' LDS waits), the arithmetic and the cache store after the q stores; the
    bytes of ``_kv_insert_row``."""

    N_FIRST = 3  # loads of ``first_thunks``

    def __init__(self, r, lane, ks, arg_kv, arg_pos, arg_cs, arg_slot, arg_cache, i32_cs_rows, i32_n, i32_nsl,
                 i64_page_b, block_size):  # fmt: skip
        self.r, self.lane, self.ks = r, lane, ks
        self.live = r < i32_n
        self.nsl = i32_nsl
        self.cache, self.page_b, self.bs = arg_cache, i64_page_b, block_size
        self.xr = _buffer_ops.create_buffer_resource_from_addr(arg_kv + fx.Int64(r) * (D * 2), num_records_bytes=D * 2)
        self.pos_r = _buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(i32_n) * 8)
        self.cs_r = _buffer_ops.create_buffer_resource_from_addr(
            arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 4)
        )
        self.sl_r = _buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=fx.Int64(i32_n) * 8)
        self.v = {}

    def first_thunks(self):
        def f():
            ld = _buffer_ops.buffer_load
            self.v["x"] = Vec(ld(self.xr, self.lane * 4, vec_width=4, dtype=fx.Int32, mask=self.live))
            self.v["pos"] = fx.Int32(ld(self.pos_r, self.r * 2, vec_width=1, dtype=fx.Int32, mask=self.live))
            self.v["slot"] = fx.Int32(ld(self.sl_r, self.r * 2, vec_width=1, dtype=fx.Int32, mask=self.live))

        return [f]

    def cs_thunks(self):
        def f():
            ld = _buffer_ops.buffer_load
            jl = self.lane % 8
            pos = self.v["pos"]
            self.v["cv"] = Vec(ld(self.cs_r, pos * ROT + jl * 4, vec_width=4, dtype=T.f32, mask=self.live))
            self.v["sv"] = Vec(ld(self.cs_r, pos * ROT + 32 + jl * 4, vec_width=4, dtype=T.f32, mask=self.live))

        return [f]

    def finish(self):
        v = self.v
        y = _clamp_scaled(_rope8(_unpack8(v["x"]), v["cv"], v["sv"], self.lane >= 56), fx.Float32(1.0) / self.ks)
        codes = Vec.from_elements(_codes(y), fx.Int32)
        slot = v["slot"]
        rec = fx.Int64(self.cache) + fx.Int64(slot // self.bs) * self.page_b + fx.Int64(slot % self.bs) * D
        cr = _buffer_ops.create_buffer_resource_from_addr(rec, num_records_bytes=D)
        _buffer_ops.buffer_store(codes, cr, self.lane * 2, mask=(slot >= 0) & (self.r < self.nsl) & self.live)


class StoreQRopeLds(StoreCLds):
    """``StoreCLds``'s LDS transpose (bf16 in, whole-row pieces out); the read side converts a lane's 8 bf16 columns
    to e4m3 codes (8 bytes into ``Q`` [rows, 32768]) or, in a RoPE quadrant, stores them as they are into ``R``
    [rows, 64, 64] (bf16). A quadrant's 16 n_b columns lie inside one head's RoPE span or outside it (16 n_b divides
    448 and 64), so the choice is uniform per store."""

    def __init__(self, Q, R, qsi, c_rows, c_idx_fn, lds_base_ptr, wave_id, n_a, n_b):
        super().__init__(Q, c_rows, N // 2, c_idx_fn, lds_base_ptr, wave_id, n_a, n_b, nt=True)
        self.qsi = qsi
        self.q_rsrc = _buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=c_rows * N)
        self.r_rsrc = _buffer_ops.create_buffer_resource(R, max_size=False, num_records_bytes=c_rows * (H * ROT * 2))
        lane = fx.thread_idx.x % 64
        self.lane_row = lane // self.pieces
        self.lane_col = (lane % self.pieces) * 8

    def _read_store(self, base_row, base_col, ti, h, buf, rope=False):
        ptr = _llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = _ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(_llvm.LoadOp(vec4, ptr, alignment=16).result)
        row = base_row + fx.Int32(ti * 16 + h * self.rows_per_read) + self.lane_row
        col = base_col + self.lane_col
        codes = Vec.from_elements(_codes(_clamp_scaled(_unpack8(data), self.qsi)), fx.Int32)
        if not rope:
            _buffer_ops.buffer_store(codes, self.q_rsrc, row * N + col, offset_is_bytes=True, cache_modifier=self.cpol)
            return
        in_head = base_col & fx.Int32(D - 1)
        _buffer_ops.buffer_store(codes, self.q_rsrc, row * N + col, offset_is_bytes=True, cache_modifier=self.cpol,
                                 mask=in_head < fx.Int32(D - ROT))  # fmt: skip
        r_off = ((row * H + (base_col >> 9)) * ROT + (in_head - fx.Int32(D - ROT)) + self.lane_col) * 2
        _buffer_ops.buffer_store(data, self.r_rsrc, r_off, offset_is_bytes=True, mask=in_head >= fx.Int32(D - ROT))

    def thunks(self, c_frag, base_row, base_col, rope=False):
        """``StoreCLds.thunks``; ``rope``: the quadrant may hold RoPE columns (c01 / c11: c00 / c10 never do)."""
        order = [("w", 0)]
        for b in range(1, self.n_a):
            order += [("w", b), ("r", b - 1)]
        order.append(("r", self.n_a - 1))
        ts = []
        for kind, ti in order:
            if kind == "w":
                ts.append(lambda ti=ti: [self._write(c_frag, ti, tj, ti % 2) for tj in range(self.n_b)])
            else:
                for h in range(self.slabs):
                    ts.append(lambda ti=ti, h=h: self._read_store(base_row, base_col, ti, h, ti % 2, rope))
        return ts

    def store(self, c_frag, base_row, base_col, rope=False):
        for t in self.thunks(c_frag, base_row, base_col, rope):
            t()

    # ---- a workgroup's last tile (``one_round``): the RoPE applied on the read side, from cos / sin in VGPRs ----

    @staticmethod
    def rope_of(base_col):
        """The quadrant at ``base_col`` (this wave's columns) holds a head's RoPE columns."""
        return (base_col & fx.Int32(D - 1)) >= fx.Int32(D - ROT)

    def _rows(self, base_row):
        """This lane's row of each read of a quadrant at ``base_row``, in (ti, h) order."""
        return [base_row + fx.Int32(ti * 16 + h * self.rows_per_read) + self.lane_row
                for ti in range(self.n_a) for h in range(self.slabs)]  # fmt: skip

    def pos_thunks(self, pos_rsrc, base_row, base_col, holder):
        """Thunks loading the position (low dword) of this lane's rows of the quadrant into ``holder``; masked off
        (no traffic, still issued: the vmcnt counts stay static) outside the RoPE columns."""
        rope = self.rope_of(base_col)
        rows = self._rows(base_row)

        def f(i, r):
            holder[i] = fx.Int32(_buffer_ops.buffer_load(pos_rsrc, r * 2, vec_width=1, dtype=fx.Int32, mask=rope))

        return [lambda i=i, r=r: f(i, r) for i, r in enumerate(rows)]

    def cs_thunks(self, cs_rsrc, pos, base_col, holder):
        """Thunks loading the 4 cos + 4 sin of this lane's 4 column pairs for each position of ``pos``."""
        rope = self.rope_of(base_col)
        pair = (((base_col & fx.Int32(D - 1)) - fx.Int32(D - ROT)) >> 1) + (self.lane_col >> 1)

        def f(i):
            p = pos[i]
            cv = Vec(_buffer_ops.buffer_load(cs_rsrc, p * ROT + pair, vec_width=4, dtype=T.f32, mask=rope))
            sv = Vec(_buffer_ops.buffer_load(cs_rsrc, p * ROT + 32 + pair, vec_width=4, dtype=T.f32, mask=rope))
            holder[i] = (cv, sv)

        return [lambda i=i: f(i) for i in range(len(pos))]

    def _read_store_rope(self, base_row, base_col, ti, h, buf, cs, rope):
        ptr = _llvm.inttoptr(
            _lds_ptr_t(), fx.as_ir_value(self.r_off[h] + fx.Int32(buf * self.buf_bytes))
        )
        vec4 = _ir.VectorType.get([4], fx.Int32.ir_type)
        data = Vec(_llvm.LoadOp(vec4, ptr, alignment=16).result)
        row = base_row + fx.Int32(ti * 16 + h * self.rows_per_read) + self.lane_row
        col = base_col + self.lane_col
        cv, sv = cs[ti * self.slabs + h]
        # the tail's arithmetic (``_rope_tile``) on the same bf16 values; outside the RoPE columns the values as
        # they are (``_read_store``)
        y = _clamp_scaled(_rope8(_unpack8(data), cv, sv, rope), self.qsi)
        _buffer_ops.buffer_store(Vec.from_elements(_codes(y), fx.Int32), self.q_rsrc, row * N + col,
                                 offset_is_bytes=True, cache_modifier=self.cpol)  # fmt: skip

    def store_rope(self, c_frag, base_row, base_col, cs):
        """``store`` of a quadrant that may hold RoPE columns, all codes into ``Q`` (no side buffer); ``cs`` from
        ``cs_thunks``."""
        rope = self.rope_of(base_col)
        order = [("w", 0)]
        for b in range(1, self.n_a):
            order += [("w", b), ("r", b - 1)]
        order.append(("r", self.n_a - 1))
        for kind, ti in order:
            if kind == "w":
                for tj in range(self.n_b):
                    self._write(c_frag, ti, tj, ti % 2)
            else:
                for h in range(self.slabs):
                    self._read_store_rope(base_row, base_col, ti, h, ti % 2, cs, rope)


def compile_q_rope_gemm(*, tiles: tuple = (4, 4), block_size: int, top: bool = False, grid_max: int = 256,
                        one_round: bool = False, kv_early: bool = False):  # fmt: skip
    """The GEMM + epilogue over the work items ``(tile_off, n_work)`` of the 256x256 parent grid (as
    ``mxfp8_gemm_4wave.compile_mxfp8_gemm_4w``; ``tiles`` = (n_a, n_b) per wave quadrant); ``top``: only the
    sub-tiles of a parent's first 128 rows are work items (a row range of at most 128 rows); ``block_size``: cache
    rows per page. The code stores are non-temporal (-2.6 us at 666 rows against cached stores). ``one_round``: a
    launch of at most ``grid_max`` work items (one tile per workgroup): the last two K-steps load no next tile, and
    the RoPE quadrants leave after the K loop with the RoPE applied on the read side of the LDS transpose, from
    positions / cos / sin loaded during those two steps: no side buffer, no RoPE tail (``R`` is not used);
    ``kv_early`` (with ``one_round``; at most 4 KV rows per workgroup): the KV row's loads go out in those steps too
    (``KvRowEarly``)."""
    use_xcd_remap = True
    N_TILES_A, N_TILES_B = tiles
    assert N_TILES_A in (2, 4) and N_TILES_B in (2, 4)
    BLOCK_M = 64 * N_TILES_A
    BLOCK_N = 64 * N_TILES_B
    LDS_BLOCK_M = BLOCK_M // 2
    LDS_BLOCK_N = BLOCK_N // 2
    SUB_M = PARENT_M // BLOCK_M  # sub-tiles per parent tile
    SUB_N = PARENT_N // BLOCK_N
    SUB_SPLIT = SUB_M * SUB_N
    SUB_ITEMS = SUB_N if top else SUB_SPLIT  # work items per parent
    assert K % 256 == 0
    K_ITERS = K // BLOCK_K  # even
    KB = K // 256  # scale blocks
    UNROLL = 4 if (K_ITERS - 4) % 4 == 0 else 2
    assert (K_ITERS - 4) % UNROLL == 0, K_ITERS
    N_ACCUMS = N_TILES_A * N_TILES_B
    assert (
        LDS_BLOCK_M * BLOCK_K <= _LDS_BUF_BYTES
        and LDS_BLOCK_N * BLOCK_K <= _LDS_BUF_BYTES
    )
    # grid_max: workgroups of the launch (256 = one per CU, persistent); a larger value gives
    # every work item its own workgroup (a plain grid), which no co-resident kernel holds back
    GRID_MAX = grid_max
    # v5: the row-stationary MFMA order with the scale-gather address accumulators
    BS = block_size
    name = (f"mxfp8_q_rope_fp8_kv_insert_h{H}_d{D}_rot{ROT}_k{K}_p{BS}" + ("_top" if top else "")
            + ("" if grid_max == 256 else f"_g{grid_max}")
            + (f"_t{N_TILES_A}x{N_TILES_B}" if tiles != (4, 4) else "")
            + ("_r1" if one_round else "") + ("kv" if kv_early else ""))  # fmt: skip
    ONE_ROUND = one_round
    KV_EARLY = kv_early
    assert one_round or not kv_early
    assert not one_round or UNROLL == 2, UNROLL
    SCALE_SLOTS = _SCALE_SLOTS
    OUT_LDS_BYTES = _N_WAVES * 2 * 16 * 32 * N_TILES_B

    @fx.struct
    class SharedStorage:
        all_lds: fx.Array[fx.Int8, 8 * _LDS_BUF_BYTES, 16]
        scale_lds: fx.Array[fx.Int8, SCALE_SLOTS * _SCALE_SLOT_BYTES, 16]
        out_lds: fx.Array[fx.Int8, OUT_LDS_BYTES, 16]

    @flyc.kernel(name=name)
    def kernel_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        Q: fx.Tensor,
        R: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        QSI: fx.Tensor,
        c_m: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        arg_kv: fx.Int64,  # [kv_rows, 512] bf16
        arg_pos: fx.Int64,  # [c_m] i64
        arg_cs: fx.Int64,  # [cs_rows, 64] fp32: cos | sin
        arg_slot: fx.Int64,  # [kv_rows] i64, < 0 skips
        arg_cache: fx.Int64,  # [pages, BS, 512] e4m3
        arg_ks: fx.Int64,  # kv scale, fp32 scalar
        i32_cs_rows: fx.Int32,
        i32_kv_rows: fx.Int32,  # KV rows this launch inserts (0: none)
        i32_nsl: fx.Int32,  # rows >= i32_nsl are not inserted
        i64_page_b: fx.Int64,  # page stride (bytes)
    ):
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _base_ptr = lds.all_lds.ptr

        def _buf(idx):
            return _Buf(_base_ptr, idx * _LDS_BUF_BYTES)

        a_cur0, a_cur1, a_next0, a_next1 = _buf(0), _buf(1), _buf(2), _buf(3)
        b_cur0, b_cur1, b_next0, b_next1 = _buf(4), _buf(5), _buf(6), _buf(7)

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        c_n = N
        n_pid_m = _ceildiv(c_m, PARENT_M)  # the parent tiles' grid
        n_blocks = _ceildiv(c_n, PARENT_N)
        grid = _min(fx.Int32(n_work), fx.Int32(GRID_MAX))
        wg = fx.Int32(fx.block_idx.x)
        my_tiles = (fx.Int32(n_work) - wg + grid - fx.Int32(1)) // grid
        wave_i = wave_id // 2
        wave_j = wave_id % 2
        A_K_STEP = BLOCK_K
        B_K_STEP = 2 * 1024  # preshuffled (16, 16): a 16-row block spans 2 KB per 128 K

        def tile_coords(t):
            """work item -> (tile_i, tile_j) in units of this kernel's tile. The parent tiles
            are indexed in the XCD order of ``_xcd_swizzle``; a sub-tile launch keeps a
            workgroup on its XCD's parents: item ``t = 8 q + x`` is sub-tile ``q % SUB_SPLIT``
            of parent ``tile_off + 8 (q / SUB_SPLIT) + x`` (``tile_off`` a multiple of 8). A
            negative / out-of-range index lands beyond M so its stores are dropped by the
            buffer bounds."""
            if const_expr(use_xcd_remap and SUB_ITEMS > 1):
                q, x = _divmod_nonneg(t, 8)
                p_intra, sub = _divmod_nonneg(q, SUB_ITEMS)
                parent = fx.Int32(tile_off) + p_intra * 8 + x
            else:
                parent, sub = _divmod_nonneg(t, SUB_ITEMS)
                parent = fx.Int32(tile_off) + parent
            if const_expr(use_xcd_remap):
                pi, pj = _xcd_swizzle(n_pid_m, n_blocks, parent)
            else:
                pi, pj = parent // n_blocks, parent % n_blocks
            si, sj = _divmod_nonneg(sub, SUB_N)
            return pi * SUB_M + si, pj * SUB_N + sj

        def tile_bases(ti, tj):
            """the g2s bases of a tile (row-major A, preshuffled W) and its scale groups"""
            return (
                (ti * BLOCK_M) * K,
                (ti * BLOCK_M + LDS_BLOCK_M) * K,
                (tj * BLOCK_N) * K,
                (tj * BLOCK_N + LDS_BLOCK_N) * K,
            )

        mfma = MfmaRowStationary(N_TILES_A, N_TILES_B)
        _scale_base_ptr = lds.scale_lds.ptr
        scale_gather = ScaleGatherLDS(
            A_scale,
            B_scale,
            K,
            lane_id,
            wave_id,
            _scale_base_ptr,
            c_m,
            c_n,
            N_TILES_A,
            N_TILES_B,
        )
        scale_gather.set_wave_base()
        # the two scale-slot LDS addresses (slot 0 / 1) precomputed once; the
        # gather's K-block offset rides the uniform soffset inside the K loop
        _gm0_s = (
            scale_gather._wave_base_s,
            fx.as_ir_value(
                fx.Int32(scale_gather._wave_base_s) + fx.Int32(_SCALE_SLOT_BYTES)
            ),
        )
        a_scale_ld = ScaleLoaderLDS(
            N_TILES_A, lane_id, wave_i, _scale_base_ptr, _SCALE_A_REGION
        )
        b_scale_ld = ScaleLoaderLDS(
            N_TILES_B, lane_id, wave_j, _scale_base_ptr, _SCALE_B_REGION
        )

        def _slot(b):
            return fx.Int32(b) % fx.Int32(SCALE_SLOTS)

        gl_off_a = _global_swizzle(lane_id, wave_id, K, N_TILES_A, False)
        gl_off_b = _global_swizzle(lane_id, wave_id, K, N_TILES_B, True)
        a_rsrc = _buffer_ops.create_buffer_resource(
            A, max_size=False, num_records_bytes=c_m * K
        )
        b_rsrc = _buffer_ops.create_buffer_resource(
            B_T, max_size=False, num_records_bytes=c_n * K
        )
        a_g2s = G2SLoaderAsm(a_rsrc, gl_off_a, N_TILES_A, wave_id)
        b_g2s = G2SLoaderAsm(b_rsrc, gl_off_b, N_TILES_B, wave_id)
        a_g2s.set_wave_base(_base_ptr)
        b_g2s.set_wave_base(_base_ptr)
        a_s2r = S2RLoader(wave_i, N_TILES_A)
        b_s2r = S2RLoader(wave_j, N_TILES_B)
        qsi_rsrc = _buffer_ops.create_buffer_resource(QSI, max_size=False, num_records_bytes=4)
        qsi = fx.Int32(
            _buffer_ops.buffer_load(qsi_rsrc, 0, vec_width=1, dtype=fx.Int32, is_scalar=True)
        ).bitcast(fx.Float32)
        store_c = StoreQRopeLds(
            Q, R, qsi, c_m, mfma.idx, lds.out_lds.ptr, wave_id, N_TILES_A, N_TILES_B
        )

        # a step issues [ac0 (n_a) | bc0 (n_b) | bc1 (n_b) | ac1 (n_a)] loads per wave: at a
        # step's top the previous step's may all be in flight; mid-step the previous step's
        # ac1 and this step's first two batches
        _MAIN_VMCNT = 2 * N_TILES_A + 2 * N_TILES_B
        _SEG2_VMCNT = 2 * N_TILES_A + N_TILES_B

        def _read_scale_thunks(block, holder):
            # the caller passes the LDS slot itself (the block's K offset rides the
            # uniform soffset, so no block -> slot math is left)
            s = block

            def _r(dst, ld, half, _s=s):
                holder[dst] = ld.read_half(_s, half)

            return [
                lambda: _r(0, a_scale_ld, 0),
                lambda: _r(1, a_scale_ld, 1),
                lambda: _r(2, b_scale_ld, 0),
                lambda: _r(3, b_scale_ld, 1),
            ]

        def _g2s_bases(bases, step):
            a0, a1, b0, b1 = bases
            st = fx.Int32(step)
            return (
                fx.Int32(a0) + st * fx.Int32(A_K_STEP),
                fx.Int32(a1) + st * fx.Int32(A_K_STEP),
                fx.Int32(b0) + st * fx.Int32(B_K_STEP),
                fx.Int32(b1) + st * fx.Int32(B_K_STEP),
            )

        def _one_step(
            parity,
            a0f,
            b0f,
            b1f_in,
            sc,
            accs,
            bufs,
            load,
            gather,
            read_block,
            zero_acc=False,
            extra=None,
            top_vmcnt=_MAIN_VMCNT,
            mid_vmcnt=_SEG2_VMCNT,
            next_reads=True,
        ):
            """One K-step: this step's 64 MFMAs with, interleaved, the LDS reads for the next
            step, the global loads ``load`` of the step after (the resolved (a0, a1, b0,
            b1) soffsets), at even steps the gather ``gather`` of the next scale block (the
            precomputed (m0, soff)), at odd steps the read of scale block ``read_block``
            (the LDS slot itself) into the VGPR carry;
            ``extra(g, c00f, c01f)`` (called before group g = 0..3 with the accumulators
            finished so far, None before) returns more thunks for that group: the stores
            of this tile's c00 / c01 in the last step, of the previous tile's c10 / c11
            in the first. A workgroup's last two steps (``one_round``) pass ``load`` /
            ``gather`` / ``read_block`` None (no next tile), their own vmcnt counts, and
            in the last step ``next_reads`` False (no LDS reads for a step after it)."""
            ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
            saR0, saR1, sbC0, sbC1 = sc
            c00f, c01f, c10f, c11f = accs
            _a1 = [None] * N_TILES_A
            _a0n = [None] * N_TILES_A
            _b0n = [None] * N_TILES_B
            _b1n = [None] * N_TILES_B
            a0_off, a1_off, b0_off, b1_off = load if load is not None else (None, None, None, None)
            _g2s = (lambda g2s, dst, off, n: _g2s_thunks(g2s, dst, off, n)) if load is not None else (lambda *a: [])
            _nxt = (lambda s2r, src, holder, n, pre: _s2r_thunks(s2r, src, holder, n, pre)) if next_reads else (
                lambda *a: [])  # fmt: skip
            _scn = [None, None, None, None]
            _rd_scn = _read_scale_thunks(read_block, _scn) if parity == 1 and read_block is not None else []
            _sc_gather = (
                []
                if parity == 1 or gather is None
                else [lambda: scale_gather.gather_soff(gather[0], gather[1])]
            )
            ex = extra if extra is not None else (lambda g, c00, c01: ())

            wait_barrier(top_vmcnt)
            il = _riffle(
                _g2s(a_g2s, ac0, a0_off, N_TILES_A),
                _s2r_thunks(a_s2r, ac1, _a1, N_TILES_A, False),
            ) + list(ex(0, None, None))
            c00f = mfma.call(
                a0f, b0f, c00f, saR0, sbC0, parity, interleave=il, zero_acc=zero_acc
            )
            il = _riffle(
                _g2s(b_g2s, bc0, b0_off, N_TILES_B), list(ex(1, c00f, None))
            )
            c01f = mfma.call(
                a0f, b1f_in, c01f, saR0, sbC1, parity, interleave=il, zero_acc=zero_acc
            )
            a1f = _a1

            if const_expr(mid_vmcnt is not None):
                wait_barrier(mid_vmcnt)
            il = (_riffle(_g2s(b_g2s, bc1, b1_off, N_TILES_B), _nxt(a_s2r, an0, _a0n, N_TILES_A, False))
                  + _sc_gather + _rd_scn[:2] + list(ex(2, c00f, c01f)))  # fmt: skip
            c10f = mfma.call(
                a1f, b0f, c10f, saR1, sbC0, parity, interleave=il, zero_acc=zero_acc
            )
            a0nf = _a0n
            il = (
                _riffle(
                    _g2s(a_g2s, ac1, a1_off, N_TILES_A),
                    _nxt(b_s2r, bn0, _b0n, N_TILES_B, True)
                    + _nxt(b_s2r, bn1, _b1n, N_TILES_B, True),
                )
                + _rd_scn[2:]
                + list(ex(3, c00f, c01f))
            )
            c11f = mfma.call(
                a1f, b1f_in, c11f, saR1, sbC1, parity, interleave=il, zero_acc=zero_acc
            )
            b0nf, b1nf = _b0n, _b1n

            sc_next = (_scn[0], _scn[1], _scn[2], _scn[3]) if parity == 1 and read_block is not None else sc
            new_bufs = (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)
            return a0nf, b0nf, b1nf, sc_next, (c00f, c01f, c10f, c11f), new_bufs

        bufs0 = (a_cur0, a_cur1, a_next0, a_next1, b_cur0, b_cur1, b_next0, b_next1)

        def _swap_bufs(bufs):
            ac0, ac1, an0, an1, bc0, bc1, bn0, bn1 = bufs
            return (an0, an1, ac0, ac1, bn0, bn1, bc0, bc1)

        n_a = N_TILES_A
        n_b = N_TILES_B
        n_ga = N_TILES_A // _PACK
        n_gb = N_TILES_B // _PACK
        n_sc = 2 * n_ga + 2 * n_gb
        _R = fx.as_ir_value

        def _flat_sc(sc):
            saR0, saR1, sbC0, sbC1 = sc
            return (
                [_R(v) for v in saR0]
                + [_R(v) for v in saR1]
                + [_R(v) for v in sbC0]
                + [_R(v) for v in sbC1]
            )

        def _unflat_sc(flat):
            o = 0
            saR0 = list(flat[o : o + n_ga])
            o += n_ga
            saR1 = list(flat[o : o + n_ga])
            o += n_ga
            sbC0 = list(flat[o : o + n_gb])
            o += n_gb
            sbC1 = list(flat[o : o + n_gb])
            return (saR0, saR1, sbC0, sbC1)

        # ---- prologue: the first tile's steps 0 / 1 and its scale blocks 0 / 1 ----
        t0 = wg
        ti0, tj0 = tile_coords(t0)
        bases0 = tile_bases(ti0, tj0)
        G0 = scale_gather.tile_group(ti0 * BLOCK_M, tj0 * BLOCK_N)
        scale_gather.set_tile_voff(G0)
        scale_gather.gather_soff(_gm0_s[0], 0)
        scale_gather.gather_soff(_gm0_s[1], 256)
        s0 = _g2s_bases(bases0, 0)
        s1 = _g2s_bases(bases0, 1)
        a_g2s.load(a_cur0, s0[0])
        b_g2s.load(b_cur0, s0[2])
        b_g2s.load(b_cur1, s0[3])
        a_g2s.load(a_cur1, s0[1])
        a_g2s.load(a_next0, s1[0])
        b_g2s.load(b_next0, s1[2])
        b_g2s.load(b_next1, s1[3])
        a_g2s.load(a_next1, s1[1])
        if const_expr(KV_EARLY):
            ks_r = _buffer_ops.create_buffer_resource_from_addr(arg_ks, num_records_bytes=4)
            kv_scale = fx.Int32(_buffer_ops.buffer_load(ks_r, 0, vec_width=1, dtype=fx.Int32, is_scalar=True))
        # 2 gathers + 32 loads in flight: a_cur0 landed at vmcnt(28), b_cur0 / b_cur1 at 20
        wait_barrier((3 * N_TILES_A) + (4 * N_TILES_B))
        if const_expr(ONE_ROUND):
            # q_scale_inv's first use is in the last step: without a use here its scalar load sinks into that step
            # and its lgkmcnt wait stalls the MFMAs (this wait has drained it already)
            _llvm.inline_asm(None, [fx.as_ir_value(qsi)], "; q_scale_inv in $0", "s", has_side_effects=True)
        if const_expr(KV_EARLY):
            _llvm.inline_asm(None, [fx.as_ir_value(kv_scale)], "; kv_scale in $0", "s", has_side_effects=True)
        a0_frag = a_s2r.load(a_cur0)
        wait_barrier((3 * N_TILES_A) + (2 * N_TILES_B))
        b0_frag = b_s2r.load(b_cur0, preshuffled=True)
        b1_frag = b_s2r.load(b_cur1, preshuffled=True)
        sc0_saR0, sc0_saR1 = a_scale_ld.read(_slot(0))
        sc0_sbC0, sc0_sbC1 = b_scale_ld.read(_slot(0))
        sc0 = (sc0_saR0, sc0_saR1, sc0_sbC0, sc0_sbC1)
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        c10_prev = [zero4] * N_ACCUMS
        c11_prev = [zero4] * N_ACCUMS

        if const_expr(ONE_ROUND):
            # ---- one tile per workgroup (n_work <= GRID_MAX): steps 0 .. K - 3 as in the tile loop; step K - 2
            # loads no next tile but the positions of this lane's rows of the RoPE quadrants, step K - 1 their
            # cos / sin (and stores c00); after the loop c10, then c01 / c11 with the RoPE applied on the read side
            # (no side buffer, no RoPE tail), then the KV rows ----
            def _pack_k(a0f, b0f, b1f, sc, accs):
                return ([_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                        + [_R(x) for q in accs for x in q])  # fmt: skip

            def _unpack_k(st):
                o = 0
                a0f = list(st[o : o + n_a])
                o += n_a
                b0f = list(st[o : o + n_b])
                o += n_b
                b1f = list(st[o : o + n_b])
                o += n_b
                sc = _unflat_sc(st[o : o + n_sc])
                o += n_sc
                q = [list(st[o + i * N_ACCUMS : o + (i + 1) * N_ACCUMS]) for i in range(4)]
                return a0f, b0f, b1f, sc, (q[0], q[1], q[2], q[3])

            r1_row = ti0 * BLOCK_M + wave_i * (N_TILES_A * 16)
            r1_col = tj0 * BLOCK_N + wave_j * (N_TILES_B * 16)
            r1_col1 = r1_col + LDS_BLOCK_N  # the c01 / c11 quadrants: the only ones that can hold RoPE columns
            r1_accs = ([None] * N_ACCUMS, [None] * N_ACCUMS, [None] * N_ACCUMS, [None] * N_ACCUMS)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0_frag, b0_frag, b1_frag, sc0, r1_accs, bufs0, _g2s_bases(bases0, 2), (_gm0_s[1], 256), None,
                zero_acc=True,
            )  # fmt: skip
            a0f, b0f, b1f, sc, accs, bufs = _one_step(1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases0, 3), None, 1)
            for kk, state in range(2, K_ITERS - 2, 2, init=_pack_k(a0f, b0f, b1f, sc, accs)):
                a0f, b0f, b1f, sc, accs = _unpack_k(state)
                bufs = bufs0
                for u in range_constexpr(2):
                    kc = fx.Int32(kk) + fx.Int32(u)
                    block = kc // fx.Int32(2) + fx.Int32(1)
                    gath = None
                    if const_expr(u == 0):
                        gath = (
                            fx.as_ir_value(fx.Int32(scale_gather._wave_base_s)
                                           + (block % fx.Int32(2)) * fx.Int32(_SCALE_SLOT_BYTES)),
                            block * fx.Int32(256),
                        )  # fmt: skip
                    rslot = None
                    if const_expr(u == 1):
                        rslot = block % fx.Int32(2)
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        u, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases0, kc + fx.Int32(2)), gath, rslot
                    )
                state = yield _pack_k(a0f, b0f, b1f, sc, accs)
            a0f, b0f, b1f, sc, accs = _unpack_k(state)

            r1_pos_rsrc = _buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(c_m) * 8)
            r1_cs_rsrc = _buffer_ops.create_buffer_resource_from_addr(
                arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 4)
            )
            n_rd = N_TILES_A * store_c.slabs  # reads (rows) of a quadrant per lane
            pos01, pos11 = [None] * n_rd, [None] * n_rd
            cs01, cs11 = [None] * n_rd, [None] * n_rd
            pos_th = store_c.pos_thunks(r1_pos_rsrc, r1_row, r1_col1, pos01) + store_c.pos_thunks(
                r1_pos_rsrc, r1_row + LDS_BLOCK_M, r1_col1, pos11
            )
            cs_th01 = store_c.cs_thunks(r1_cs_rsrc, pos01, r1_col1, cs01)
            cs_th11 = store_c.cs_thunks(r1_cs_rsrc, pos11, r1_col1, cs11)
            r1_wave = fx.Int32(fx.rocdl.readfirstlane(_T.i32, fx.as_ir_value(fx.Int32(fx.thread_idx.x // 64))))
            kv_first, kv_cs = [], []
            if const_expr(KV_EARLY):
                kv_row = KvRowEarly(wg * _N_WAVES + r1_wave, lane_id, kv_scale.bitcast(fx.Float32), arg_kv, arg_pos,
                                    arg_cs, arg_slot, arg_cache, i32_cs_rows, i32_kv_rows, i32_nsl, i64_page_b, BS)
                kv_first, kv_cs = kv_row.first_thunks(), kv_row.cs_thunks()
            n_pos = len(pos_th) + (KvRowEarly.N_FIRST if KV_EARLY else 0)  # loads of step K - 2's extras

            def _pos_extra(g, c00, c01):
                if const_expr(g == 0):
                    return pos_th + kv_first
                return ()

            # step K - 2: the positions before the mid-step wait (which then allows step K - 3's ac1 and them)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, None, None, None, extra=_pos_extra, mid_vmcnt=N_TILES_A + n_pos
            )
            n_t3 = (store_c.n_thunks + 2) // 3

            def _last_extra_r1(g, c00, c01):
                if const_expr(g == 0):
                    return ()
                t00 = store_c.thunks(c00, r1_row, r1_col)
                if const_expr(g == 1):
                    return t00[:n_t3]
                if const_expr(g == 2):
                    return t00[n_t3 : 2 * n_t3] + cs_th01
                return t00[2 * n_t3 :] + cs_th11 + kv_cs

            # step K - 1: nothing in flight at its top but the positions (step K - 2 loaded no operands)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, None, None, None, extra=_last_extra_r1, top_vmcnt=0,
                mid_vmcnt=None, next_reads=False,
            )  # fmt: skip
            store_c.store(accs[2], r1_row + LDS_BLOCK_M, r1_col)
            store_c.store_rope(accs[1], r1_row, r1_col1, cs01)
            store_c.store_rope(accs[3], r1_row + LDS_BLOCK_M, r1_col1, cs11)
            if const_expr(KV_EARLY):
                kv_row.finish()
                return
            for r in range(wg * _N_WAVES + r1_wave, i32_kv_rows, grid * _N_WAVES):
                _kv_insert_row(r, lane_id, arg_kv, arg_pos, arg_cs, arg_slot, arg_cache, arg_ks, i32_cs_rows,
                               i32_kv_rows, i32_nsl, i64_page_b, BS)  # fmt: skip
            return

        # ---- the tile loop: state = fragments of the tile's step 0, its scale block 0, the
        # previous tile's c10 / c11 (stored during this tile's first step), the tile index
        tile_state = (
            [_R(x) for x in a0_frag] + [_R(x) for x in b0_frag] + [_R(x) for x in b1_frag] + _flat_sc(sc0)
            + [_R(x) for x in c10_prev] + [_R(x) for x in c11_prev] + [_R(fx.Int32(t0)), _R(fx.Int32(-1))]
        )  # fmt: skip
        for jt, tstate in range(0, my_tiles, 1, init=tile_state):
            off = 0
            a0f = list(tstate[off : off + n_a])
            off += n_a
            b0f = list(tstate[off : off + n_b])
            off += n_b
            b1f = list(tstate[off : off + n_b])
            off += n_b
            sc = _unflat_sc(tstate[off : off + n_sc])
            off += n_sc
            c10p = list(tstate[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11p = list(tstate[off : off + N_ACCUMS])
            off += N_ACCUMS
            t_cur = fx.Int32(tstate[off])
            t_prev = fx.Int32(tstate[off + 1])
            t_next = t_cur + grid
            ti, tj = tile_coords(t_cur)
            bases = tile_bases(ti, tj)
            G = scale_gather.tile_group(ti * BLOCK_M, tj * BLOCK_N)
            scale_gather.set_tile_voff(G)
            # the next tile (the last tile loads a tile beyond the grid: rows beyond M read
            # zero through the buffer bounds and nothing of it is stored)
            tin, tjn = tile_coords(t_next)
            bases_n = tile_bases(tin, tjn)
            Gn = scale_gather.tile_group(tin * BLOCK_M, tjn * BLOCK_N)
            # the previous tile's c10 / c11 store bases (row beyond M when there is none)
            tip, tjp = tile_coords(t_prev)
            has_prev = t_prev >= fx.Int32(0)
            prev_row1 = fx.arith.select(
                has_prev,
                tip * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M,
                fx.Int32(c_m),
            )
            prev_col0 = fx.arith.select(
                has_prev, tjp * BLOCK_N + wave_j * (N_TILES_B * 16), fx.Int32(0)
            )
            prev_col1 = fx.arith.select(has_prev, prev_col0 + LDS_BLOCK_N, fx.Int32(0))
            base_row = ti * BLOCK_M + wave_i * (N_TILES_A * 16)
            base_col = tj * BLOCK_N + wave_j * (N_TILES_B * 16)

            accs = (
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
                [None] * N_ACCUMS,
            )
            # step 0: zero accumulators, the previous tile's c10 / c11 stores spread over the
            # groups before the new c10 (born in group 2) / c11 (group 3), gather block 1
            prev_thunks = store_c.thunks(c10p, prev_row1, prev_col0) + store_c.thunks(
                c11p, prev_row1, prev_col1, rope=True
            )
            n_prev3 = (
                len(prev_thunks) + 2
            ) // 3  # over the three groups before the new c11
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0, a0f, b0f, b1f, sc, accs, bufs0, _g2s_bases(bases, 2), (_gm0_s[1], 256), None, zero_acc=True,
                extra=lambda g, c00, c01: prev_thunks[n_prev3 * g : n_prev3 * (g + 1)],
            )  # fmt: skip
            # step 1: read block 1
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1, a0f, b0f, b1f, sc, accs, bufs, _g2s_bases(bases, 3), None, 1
            )
            # the four g2s streams advance by uniform strides and the gather
            # block by 256 B; carry them as uniform accumulators (incremented
            # per step) instead of recomputing base | (step << s) every K-step
            ka0 = fx.Int32(bases[0]) + fx.Int32(4 * A_K_STEP)
            ka1 = fx.Int32(bases[1]) + fx.Int32(4 * A_K_STEP)
            kb0 = fx.Int32(bases[2]) + fx.Int32(4 * B_K_STEP)
            kb1 = fx.Int32(bases[3]) + fx.Int32(4 * B_K_STEP)
            kg = fx.Int32(512)  # gather block soff at kk=2: block 2 << 8
            init_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg)]
            )  # fmt: skip
            for kk, state in range(2, K_ITERS - 2, UNROLL, init=init_state):
                off = 0
                a0f = list(state[off : off + n_a])
                off += n_a
                b0f = list(state[off : off + n_b])
                off += n_b
                b1f = list(state[off : off + n_b])
                off += n_b
                sc = _unflat_sc(state[off : off + n_sc])
                off += n_sc
                c00f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c01f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c10f = list(state[off : off + N_ACCUMS])
                off += N_ACCUMS
                c11f = list(state[off : off + N_ACCUMS])
                accs = (c00f, c01f, c10f, c11f)
                bufs = bufs0
                off += N_ACCUMS  # past c11f: the uniform address accumulators
                ka0 = fx.Int32(state[off])
                ka1 = fx.Int32(state[off + 1])
                kb0 = fx.Int32(state[off + 2])
                kb1 = fx.Int32(state[off + 3])
                kg = fx.Int32(state[off + 4])
                for u in range_constexpr(UNROLL):
                    if const_expr(UNROLL == 4):
                        # kk == 2 (mod 4): u=0 gathers an even block (slot 0), u=2 an
                        # odd one (slot 1) -- gather m0 slots folded; read slots stay
                        # runtime (see below).
                        lds_off = (ka0, ka1, kb0, kb1)
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (
                                _gm0_s[u // 2],
                                kg if u == 0 else kg + fx.Int32(256),
                            )
                        rslot = None
                        if const_expr(u % 2 == 1):
                            # keep the read slot a runtime value: folding it to a
                            # constant made LLVM un-pair the scale ds_read2st64
                            # into 2 ds_read_b32 (+2 LDS/step at the ISA gate)
                            rslot = (
                                fx.Int32(kk) // fx.Int32(2) + fx.Int32(1 + u // 2)
                            ) % fx.Int32(2)
                    else:
                        kc = fx.Int32(kk) + fx.Int32(u)
                        block = kc // fx.Int32(2) + fx.Int32(1)
                        lds_off = _g2s_bases(bases, kc + fx.Int32(2))
                        gath = None
                        if const_expr(u % 2 == 0):
                            gath = (
                                fx.as_ir_value(
                                    fx.Int32(scale_gather._wave_base_s)
                                    + (block % fx.Int32(2))
                                    * fx.Int32(_SCALE_SLOT_BYTES)
                                ),
                                block * fx.Int32(256),
                            )
                        rslot = None
                        if const_expr(u % 2 == 1):
                            rslot = block % fx.Int32(2)
                    a0f, b0f, b1f, sc, accs, bufs = _one_step(
                        u % 2,
                        a0f,
                        b0f,
                        b1f,
                        sc,
                        accs,
                        bufs,
                        lds_off,
                        gath,
                        rslot,
                    )
                    ka0 = ka0 + fx.Int32(A_K_STEP)
                    ka1 = ka1 + fx.Int32(A_K_STEP)
                    kb0 = kb0 + fx.Int32(B_K_STEP)
                    kb1 = kb1 + fx.Int32(B_K_STEP)
                new_state = (
                    [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                    + [_R(x) for x in accs[0]] + [_R(x) for x in accs[1]] + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]]
                    + [_R(ka0), _R(ka1), _R(kb0), _R(kb1), _R(kg + fx.Int32(UNROLL * 128))]
                )  # fmt: skip
                state = yield new_state

            off = 0
            a0f = list(state[off : off + n_a])
            off += n_a
            b0f = list(state[off : off + n_b])
            off += n_b
            b1f = list(state[off : off + n_b])
            off += n_b
            sc = _unflat_sc(state[off : off + n_sc])
            off += n_sc
            c00f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c01f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c10f = list(state[off : off + N_ACCUMS])
            off += N_ACCUMS
            c11f = list(state[off : off + N_ACCUMS])
            accs = (c00f, c01f, c10f, c11f)
            # step K_ITERS - 2 (even): loads of the next tile's step 0, gather of its block 0
            scale_gather.set_tile_voff(Gn)
            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                0,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs0,
                _g2s_bases(bases_n, 0),
                (_gm0_s[0], 0),
                None,
            )
            # step K_ITERS - 1 (odd): loads of the next tile's step 1, read of its block 0;
            # this tile's c00 / c01 stored over the groups after their last MFMAs (c00: 1..3,
            # c01: 2..3; the two quadrants' thunks stay concatenated, they share the LDS buffer)
            n_q3 = (
                2 * store_c.n_thunks + 2
            ) // 3  # thunks per group: two quadrants over 3 groups

            def _last_extra(g, c00, c01):
                # (compile-time python only: no mutable state -- the DSL rewriter turns
                # body-level literals into None -- and every `if` under const_expr)
                if const_expr(g == 0):
                    return ()
                t00 = store_c.thunks(c00, base_row, base_col)
                if const_expr(g == 1):
                    return t00[:n_q3]
                t01 = store_c.thunks(c01, base_row, base_col + LDS_BLOCK_N, rope=True)
                if const_expr(g == 2):
                    return t00[n_q3:] + t01[: 2 * n_q3 - len(t00)]
                return t01[2 * n_q3 - len(t00) :]

            a0f, b0f, b1f, sc, accs, bufs = _one_step(
                1,
                a0f,
                b0f,
                b1f,
                sc,
                accs,
                bufs,
                _g2s_bases(bases_n, 1),
                None,
                0,
                extra=_last_extra,
            )
            new_tile_state = (
                [_R(x) for x in a0f] + [_R(x) for x in b0f] + [_R(x) for x in b1f] + _flat_sc(sc)
                + [_R(x) for x in accs[2]] + [_R(x) for x in accs[3]] + [_R(t_next), _R(t_cur)]
            )  # fmt: skip
            tstate = yield new_tile_state

        # ---- epilogue: the last tile's c10 / c11 ----
        off = n_a + 2 * n_b + n_sc
        c10_last = list(tstate[off : off + N_ACCUMS])
        off += N_ACCUMS
        c11_last = list(tstate[off : off + N_ACCUMS])
        off += N_ACCUMS
        t_last = fx.Int32(tstate[off + 1])
        til, tjl = tile_coords(t_last)
        last_row1 = til * BLOCK_M + wave_i * (N_TILES_A * 16) + LDS_BLOCK_M
        last_col0 = tjl * BLOCK_N + wave_j * (N_TILES_B * 16)
        store_c.store(c10_last, last_row1, last_col0)
        store_c.store(c11_last, last_row1, last_col0 + LDS_BLOCK_N, rope=True)

        # ---- the RoPE columns of this workgroup's tiles (its own side-buffer stores, now complete) and its share of
        # the KV rows; the K pipeline has drained ----
        wait_barrier(0)
        tid = fx.thread_idx.x
        jl = tid % 8
        r_sub = tid // 8
        side_rsrc = _buffer_ops.create_buffer_resource(R, max_size=False, num_records_bytes=c_m * (H * ROT * 2))
        q_rsrc = _buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=c_m * N)
        pos_rsrc = _buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=fx.Int64(c_m) * 8)
        cs_rsrc = _buffer_ops.create_buffer_resource_from_addr(
            arg_cs, num_records_bytes=fx.Int64(i32_cs_rows) * (ROT * 4)
        )
        for t2 in range(wg, fx.Int32(n_work), grid):
            ti2, tj2 = tile_coords(t2)
            if ((tj2 * BLOCK_N + (BLOCK_N - 1)) & (D - 1)) >= D - ROT:
                _rope_tile(side_rsrc, q_rsrc, pos_rsrc, cs_rsrc, qsi, ti2 * BLOCK_M, (tj2 * BLOCK_N) >> 9, r_sub,
                           jl, BLOCK_M // 32)  # fmt: skip
        wave_u = fx.Int32(fx.rocdl.readfirstlane(_T.i32, fx.as_ir_value(fx.Int32(fx.thread_idx.x // 64))))
        for r in range(wg * _N_WAVES + wave_u, i32_kv_rows, grid * _N_WAVES):
            _kv_insert_row(r, lane_id, arg_kv, arg_pos, arg_cs, arg_slot, arg_cache, arg_ks, i32_cs_rows,
                           i32_kv_rows, i32_nsl, i64_page_b, BS)

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B_T: fx.Tensor,
        Q: fx.Tensor,
        R: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        QSI: fx.Tensor,
        c_m: fx.Int32,
        tile_off: fx.Int32,
        n_work: fx.Int32,
        arg_kv: fx.Int64,
        arg_pos: fx.Int64,
        arg_cs: fx.Int64,
        arg_slot: fx.Int64,
        arg_cache: fx.Int64,
        arg_ks: fx.Int64,
        i32_cs_rows: fx.Int32,
        i32_kv_rows: fx.Int32,
        i32_nsl: fx.Int32,
        i64_page_b: fx.Int64,
        stream: fx.Stream,
    ):
        """work items [tile_off, tile_off + n_work / SUB_SPLIT) of the parent grid
        ceil(M / 256) x ceil(N / 256); the whole GEMM is (0, parents * SUB_SPLIT)"""
        grid_x = _min(n_work, fx.Int32(GRID_MAX))
        kernel_gemm(
            A, B_T, Q, R, A_scale, B_scale, QSI, c_m, tile_off, n_work, arg_kv, arg_pos, arg_cs, arg_slot, arg_cache,
            arg_ks, i32_cs_rows, i32_kv_rows, i32_nsl, i64_page_b,
            value_attrs={"rocdl.waves_per_eu": 1, "rocdl.flat_work_group_size": "256,256"},
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)  # fmt: skip

    launch_gemm.kernel_name = name
    launch_gemm.sub_split = SUB_SPLIT
    return launch_gemm

