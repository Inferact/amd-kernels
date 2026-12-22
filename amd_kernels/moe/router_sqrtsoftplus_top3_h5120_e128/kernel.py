# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Router GEMM (bf16 x [M, 5120] by the gate [128, 5120], fp32 accumulate) and the sqrt-softplus biased top-3.

GEMM: a workgroup owns ``16 a`` tokens x ``16 b`` experts of one of ``ksp`` k-slices. Its ``kw`` waves run MFMA
16x16x32 bf16 (gate rows as the A operand, x as B; both loaded straight from global memory, k contiguous per lane) over
consecutive k-steps and are summed in wave order through LDS; the slice's partial tile goes to global memory. Every
kernel launch starts with cold L2, so the slices and tiles are chosen to put every CU to work on a few KB.

Top-3: one wave per token, 2 consecutive experts per lane. It sums the ``ksp`` partials in slice order, then three
rounds of a wave argmax over ``score + bias`` (a DPP max tree, the lowest lane among equal values, so ties go to the
lowest id); a pick's weight is ``(score + bias) - bias`` in fp32 (as vLLM's kernel, which decodes it from the argmax
key), scaled to sum ``routed_scaling_factor`` in slot order (padding rows: id -1, weight 0).

EPLB (optional): lane k maps its pick to a physical replica, ``map[id, hash(t) % replicas[id]]`` with the Knuth
multiplicative hash of the token index (as vLLM's ``eplb_map_and_record``, so the choice is identical), and counts it
into the int32 per-slot load with a relaxed agent-scope atomic when recording is on and ``t`` is below the unpadded
token count. The ids written are then physical slots.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

H, E, TOPK = 5120, 128, 3
STEPS = H // 32
LOG2E = 1.4426950408889634
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}
DPP_TREE = (0xB1, 0x4E, 0x141, 0x140, 0x142, 0x143)  # quad_perm, row_half_mirror, row_mirror, row_bcast 15 / 31


def compile_router_gemm(a: int, b: int, ksp: int, kw: int, chunk: int, xm: int, xn: int, wshuf: bool = False):
    """``a`` x ``b`` 16-token x 16-expert MFMA tiles per workgroup, k split ``ksp`` ways over workgroups and ``kw`` ways
    over a workgroup's waves; ``chunk`` k-steps loaded per batch. Workgroup i runs on XCD i % 8, which is one of ``xm``
    token slabs x ``xn`` expert slabs, so the XCD's L2 serves its slab's re-reads. ``wshuf``: the gate in the load-time
    layout [expert tile, k step, lane, 8] (``host.shuffle_gate``), a wave's weight fragment one 1 KB run."""
    assert E % (16 * b) == 0 and STEPS % (ksp * kw) == 0 and xm * xn == 8 and E // (16 * b) % xn == 0
    SPW = STEPS // ksp // kw  # k-steps per wave
    assert SPW % chunk == 0
    TM, TN = 16 * a, 16 * b
    NG = E // TN  # expert groups
    NGX = NG // xn  # expert groups per XCD
    name = f"router_gemm_bf16_h5120_e128_t{TM}x{TN}_s{ksp}_w{kw}_c{chunk}_x{xm}{xn}" + ("_ws" if wshuf else "")

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, kw * TM * TN]

    def mfma(wv, xv, acc):
        av = Vec(wv).bitcast(fx.BFloat16)
        bv = Vec(xv).bitcast(fx.BFloat16)
        return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [av, bv, acc, 0, 0, 0]))

    @flyc.kernel(name=name, known_block_size=[64 * kw, 1, 1])
    def kernel(
        arg_x: fx.Int64,  # [m, H] bf16, row stride i32_sx
        arg_w: fx.Int64,  # [E, H] bf16
        arg_p: fx.Int64,  # partials [ksp, m, E] fp32
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
    ):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n_mg = (i32_m + TM - 1) // TM
        mgs = (n_mg + xm - 1) // xm  # token groups per slab
        xcd = bid % 8
        local = bid // 8
        mgl = local % mgs
        rest = local // mgs
        s = rest % ksp
        ngl = rest // ksp
        mg = (xcd // xn) * mgs + mgl
        ng = (xcd % xn) * NGX + ngl
        if (mg < n_mg) & (ngl < NGX):
            m0 = mg * TM
            n0 = ng * TN
            smem = fx.SharedAllocator().allocate(Shared).peek()
            part = smem.part.ptr
            xr = buffer_ops.create_buffer_resource_from_addr(
                arg_x, num_records_bytes=fx.Int64(i32_m) * fx.Int64(i32_sx * 2)
            )
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=E * H * 2)
            q = lane // 16
            rows = [m0 + ai * 16 + lane % 16 for ai in range_constexpr(a)]
            nrow = [n0 + bj * 16 + lane % 16 for bj in range_constexpr(b)]

            def load(step):
                k0 = step * 32 + q * 8
                xs = [
                    Vec(buffer_ops.buffer_load(xr, (rows[ai] * i32_sx + k0) >> 1, vec_width=4, dtype=fx.Int32,
                                               mask=rows[ai] < i32_m))
                    for ai in range_constexpr(a)
                ]
                if const_expr(wshuf):
                    ws = [
                        Vec(buffer_ops.buffer_load(wr, (((n0 // 16 + bj) * STEPS + step) * 64 + lane) * 4, vec_width=4,
                                                   dtype=fx.Int32))
                        for bj in range_constexpr(b)
                    ]
                else:
                    ws = [
                        Vec(buffer_ops.buffer_load(wr, (nrow[bj] * H + k0) >> 1, vec_width=4, dtype=fx.Int32))
                        for bj in range_constexpr(b)
                    ]
                return xs, ws

            acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(b)] for _ in range_constexpr(a)]
            base = (s * kw + wave) * SPW
            nch = SPW // chunk
            cur = [load(base + j) for j in range_constexpr(chunk)]
            for c in range_constexpr(nch):
                nxt = [load(base + (c + 1) * chunk + j) for j in range_constexpr(chunk)] if c + 1 < nch else None
                for j in range_constexpr(chunk):
                    xs, ws = cur[j]
                    for ai in range_constexpr(a):
                        for bj in range_constexpr(b):
                            acc[ai][bj] = mfma(ws[bj], xs[ai], acc[ai][bj])
                cur = nxt
            pr = buffer_ops.create_buffer_resource_from_addr(
                arg_p, num_records_bytes=fx.Int64(ksp) * fx.Int64(i32_m) * (E * 4)
            )
            if kw == 1:
                for ai in range_constexpr(a):
                    for bj in range_constexpr(b):
                        tok = rows[ai]
                        buffer_ops.buffer_store(
                            acc[ai][bj], pr, (s * i32_m + tok) * E + n0 + bj * 16 + q * 4, mask=tok < i32_m
                        )
            else:
                for ai in range_constexpr(a):
                    for bj in range_constexpr(b):
                        for i in range_constexpr(4):
                            part[wave * (TM * TN) + (ai * 16 + lane % 16) * TN + bj * 16 + q * 4 + i] = acc[ai][bj][i]
                fx.gpu.barrier()
                for r in range_constexpr((TM * TN // 4 + 64 * kw - 1) // (64 * kw)):
                    e = (r * 64 * kw + tx) * 4  # four consecutive experts of one token
                    if e < TM * TN:
                        v = [part[e + i] for i in range_constexpr(4)]
                        for w in range_constexpr(1, kw):
                            v = [v[i] + part[w * (TM * TN) + e + i] for i in range_constexpr(4)]
                        tok = m0 + e // TN
                        buffer_ops.buffer_store(
                            Vec.from_elements(v, fx.Float32), pr, (s * i32_m + tok) * E + n0 + e % TN, mask=tok < i32_m
                        )

    @flyc.jit
    def launch_router_gemm(
        arg_x: fx.Int64,
        arg_w: fx.Int64,
        arg_p: fx.Int64,
        i32_m: fx.Int32,
        i32_sx: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_x, arg_w, arg_p, i32_m, i32_sx).launch(
            grid=(fx.Int64(8 * ((((i32_m + TM - 1) // TM) + xm - 1) // xm) * ksp * NGX), 1, 1), block=(64 * kw, 1, 1), stream=stream
        )

    launch_router_gemm.kernel_name = name
    launch_router_gemm.compile_hints = PRELOAD_HINTS
    return launch_router_gemm


def _dpp(v, ctrl):
    """v_mov_b32_dpp; an invalid source lane keeps its value (the lane-63 result never reads one)."""
    return fx.Int32(_rocdl_ops.update_dpp(T.i32, fx.as_ir_value(v), fx.as_ir_value(v), ctrl, 0xF, 0xF, False))


def _score(x):
    """sqrt(softplus(x)), x itself above 20; the exp is the fast exp2 (``__expf``), the log and sqrt are the accurate
    ones, as vLLM's ``topk_softplus_sqrt``."""
    e = fx.Float32(_rocdl_ops.exp2(T.f32, fx.as_ir_value(x * fx.Float32(LOG2E))))
    sp = (x > fx.Float32(20.0)).select(x, fx.math.log(fx.Float32(1.0) + e))
    return fx.Float32(fx.math.sqrt(sp))


def _atomic_add_i32(addr, v):
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), fx.Int64(addr))
    _llvm.AtomicRMWOp(_llvm.AtomicBinOp.add, ptr.llvm_ptr, fx.Int32(v).ir_value(), _llvm.AtomicOrdering.monotonic,
                      syncscope="agent", alignment=4)


KNUTH = 2654435769 - 2**32  # floor(2^32 / phi) as int32, the multiplier of vLLM's eplb_map_and_record


def _eplb_preload(lane, epl, arg_rc, arg_rec, arg_unpad, eplb):
    """The replica counts of the lane's experts, the record flag and the unpadded count, loaded with the partials so
    the chain after the top-k is the map load alone."""
    # int64 tables: the low word holds the value (little endian, |value| < 2^31)
    rcr = buffer_ops.create_buffer_resource_from_addr(arg_rc, num_records_bytes=E * 8)
    v = [Vec(buffer_ops.buffer_load(rcr, lane * (2 * epl) + 4 * j, vec_width=4, dtype=fx.Int32))
         for j in range(epl // 2)]
    rcs = [fx.Int32(v[i // 2][2 * (i % 2)]) for i in range(epl)]
    rr = buffer_ops.create_buffer_resource_from_addr(arg_rec, num_records_bytes=1)
    rec = fx.Int32(buffer_ops.buffer_load(rr, 0, vec_width=1, dtype=fx.Int8)) != 0
    unpad = None
    if eplb == 2:
        ur = buffer_ops.create_buffer_resource_from_addr(arg_unpad, num_records_bytes=4)
        unpad = fx.Int32(buffer_ops.buffer_load(ur, 0, vec_width=1, dtype=fx.Int32))
    return rcs, rec, unpad


def _eplb_place(out_id, rc, keep, t, arg_map, rec, unpad, i32_stride, i32_nphys):
    """The physical slot of a lane's pick and whether to count it (the module docstring)."""
    valid = keep & (out_id >= 0) & (out_id < E) & (rc > 0)
    sid = valid.select(out_id, fx.Int32(0))
    rc = valid.select(rc, fx.Int32(1))
    # the hash is below 2^32 and 0 < rc < 2^31: a wrapping 32-bit multiply and an unsigned remainder
    hashed = _arith.MulIOp(fx.as_ir_value(fx.Int32(t)), fx.as_ir_value(fx.Int32(KNUTH))).result
    slot = fx.Int32(_arith.RemUIOp(hashed, fx.as_ir_value(rc)).result)
    mr = buffer_ops.create_buffer_resource_from_addr(arg_map, num_records_bytes=fx.Int64(E) * fx.Int64(i32_stride) * 8)
    phys = fx.Int32(buffer_ops.buffer_load(mr, (sid * i32_stride + slot) * 2, vec_width=1, dtype=fx.Int32))
    phys = valid.select(phys, fx.Int32(-1))
    count = rec & (phys >= 0) & (phys < i32_nphys)
    if unpad is not None:
        count = count & (t < unpad)
    return phys, count


def compile_router_topk(ksp: int, has_padding: bool, eplb: int = 0):
    """``eplb``: 0 logical ids; 1 physical ids with the EPLB map and load recording; 2 as 1, recording only rows below
    the unpadded token count."""
    name = (f"router_sqrtsoftplus_top3_e128_s{ksp}" + ("_padding" if has_padding else "")
            + ("" if not eplb else "_eplb" if eplb == 1 else "_eplb_unpad"))
    EPL = E // 64  # experts per lane: lane l holds experts 2 l, 2 l + 1, so the lowest lane is the lowest id

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def kernel(
        arg_p: fx.Int64,  # partials [ksp, m, E] fp32
        arg_bias: fx.Int64,  # [E] fp32
        arg_pad: fx.Int64,  # [m] u8 (padding rows), unused without padding
        arg_w: fx.Int64,  # [m, 3] fp32
        arg_ids: fx.Int64,  # [m, 3] int32
        i32_m: fx.Int32,
        i32_scale: fx.Int32,  # routed_scaling_factor (fp32 bits)
        arg_map: fx.Int64,  # [E, i32_stride] int64 logical -> physical slots (-1 past the replicas), EPLB only
        arg_rc: fx.Int64,  # [E] int64 replica counts
        arg_load: fx.Int64,  # [i32_nphys] int32 per-slot load
        arg_rec: fx.Int64,  # bool scalar: record the load
        arg_unpad: fx.Int64,  # int32 scalar: unpadded token count (eplb == 2)
        i32_stride: fx.Int32,
        i32_nphys: fx.Int32,
    ):
        lane = fx.thread_idx.x
        t = fx.block_idx.x
        if t < i32_m:
            lr = buffer_ops.create_buffer_resource_from_addr(
                arg_p, num_records_bytes=fx.Int64(ksp) * fx.Int64(i32_m) * (E * 4)
            )
            br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=E * 4)
            wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=fx.Int64(i32_m) * (TOPK * 4))
            ir = buffer_ops.create_buffer_resource_from_addr(arg_ids, num_records_bytes=fx.Int64(i32_m) * (TOPK * 4))
            neg_inf = fx.Float32(float("-inf"))

            def load_lane(res, off):
                v = [Vec(buffer_ops.buffer_load(res, off + 2 * j, vec_width=2, dtype=fx.Float32)) for j in range_constexpr(EPL // 2)]
                return [fx.Float32(v[i // 2][i % 2]) for i in range_constexpr(EPL)]

            parts = [load_lane(lr, (p * i32_m + t) * E + lane * EPL) for p in range_constexpr(ksp)]
            bias = load_lane(br, lane * EPL)
            if const_expr(eplb):
                rcs, rec, unpad = _eplb_preload(lane, EPL, arg_rc, arg_rec, arg_unpad, eplb)
            ch = []
            for i in range_constexpr(EPL):
                x = parts[0][i]
                for p in range_constexpr(1, ksp):
                    x = x + parts[p][i]
                s = _score(x)
                c = s + bias[i]
                ch.append((c == c).select(c, fx.Float32(-1e30)))
            total = fx.Float32(0.0)
            out_id = fx.Int32(0)
            out_w = fx.Float32(0.0)
            out_rc = fx.Int32(1)
            for k in range_constexpr(TOPK):
                mv = ch[0]
                bi = fx.Int32(0)
                for i in range_constexpr(1, EPL):
                    take = ch[i] > mv
                    mv = take.select(ch[i], mv)
                    bi = take.select(fx.Int32(i), bi)
                r = mv
                for ctrl in DPP_TREE:
                    d = _dpp(r.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
                    r = (d > r).select(d, r)
                vmax = fx.Int32(fx.rocdl.readlane(T.i32, r.bitcast(fx.Int32), fx.Int32(63))).bitcast(fx.Float32)
                win = fx.Int32(fx.math.cttz(fx.Int64(fx.rocdl.ballot(T.i64, mv == vmax))).to(fx.Int32))
                idx = win * EPL + fx.Int32(fx.rocdl.readlane(T.i32, bi, win))
                bsel = bias[0]
                for i in range_constexpr(1, EPL):
                    bsel = (bi == i).select(bias[i], bsel)
                w = fx.Int32(fx.rocdl.readlane(T.i32, (mv - bsel).bitcast(fx.Int32), win)).bitcast(fx.Float32)
                if const_expr(eplb):
                    rsel = rcs[0]
                    for i in range_constexpr(1, EPL):
                        rsel = (bi == i).select(rcs[i], rsel)
                    out_rc = (lane == k).select(fx.Int32(fx.rocdl.readlane(T.i32, rsel, win)), out_rc)
                hit = lane == win
                for i in range_constexpr(EPL):
                    ch[i] = (hit & (bi == i)).select(neg_inf, ch[i])
                total = total + w
                out_id = (lane == k).select(idx, out_id)
                out_w = (lane == k).select(w, out_w)
            factor = i32_scale.bitcast(fx.Float32) / (total > fx.Float32(0.0)).select(total, fx.Float32(1.0))
            out_w = out_w * factor
            keep = lane < TOPK
            if has_padding:
                pr = buffer_ops.create_buffer_resource_from_addr(arg_pad, num_records_bytes=(i32_m + 3) // 4 * 4)
                word = fx.Int32(buffer_ops.buffer_load(pr, t // 4, vec_width=1, dtype=fx.Int32))
                pad = ((word >> ((t % 4) * 8)) & 0xFF) != 0
                out_w = pad.select(fx.Float32(0.0), out_w)
                out_id = pad.select(fx.Int32(-1), out_id)
            if const_expr(eplb):
                out_id, count = _eplb_place(out_id, out_rc, keep, t, arg_map, rec, unpad, i32_stride, i32_nphys)
                if count:
                    _atomic_add_i32(arg_load + fx.Int64(out_id) * 4, 1)
            buffer_ops.buffer_store(out_w, wr, t * TOPK + lane, mask=keep)
            buffer_ops.buffer_store(out_id, ir, t * TOPK + lane, mask=keep)

    @flyc.jit
    def launch_router_topk(
        arg_p: fx.Int64,
        arg_bias: fx.Int64,
        arg_pad: fx.Int64,
        arg_w: fx.Int64,
        arg_ids: fx.Int64,
        i32_m: fx.Int32,
        i32_scale: fx.Int32,
        arg_map: fx.Int64,
        arg_rc: fx.Int64,
        arg_load: fx.Int64,
        arg_rec: fx.Int64,
        arg_unpad: fx.Int64,
        i32_stride: fx.Int32,
        i32_nphys: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_p, arg_bias, arg_pad, arg_w, arg_ids, i32_m, i32_scale, arg_map, arg_rc, arg_load, arg_rec,
               arg_unpad, i32_stride, i32_nphys).launch(
            grid=(fx.Int64(i32_m), 1, 1), block=(64, 1, 1), stream=stream
        )

    launch_router_topk.kernel_name = name
    launch_router_topk.compile_hints = PRELOAD_HINTS
    return launch_router_topk
