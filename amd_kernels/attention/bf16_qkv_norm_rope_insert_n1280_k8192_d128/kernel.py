# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Attention prologue in one launch: y = x [M, 8192] @ Wqkv^T (N 1280 = 8 q + 1 k + 1 v heads of 128, bf16), then
per head the RMS norm (q, k; fp32 weights), interleaved RoPE (sliding layers) and the K / V insert into the paged
cache (bf16, or e4m3 of value / scale), q / k / v also written to ``out`` [M, 1280] bf16.

GEMM: the weight-streaming mainloop of ``gemm/bf16_skinny_common`` (load-time packed W read with nontemporal 16-byte
lane loads straight into v_mfma_f32_16x16x32_bf16 operands, activations through an LDS ring of asynchronous DMAs).
A workgroup owns WN * NG 16-column groups inside one head, one M tile of 16 MT rows and K / S of the reduction.
Every workgroup publishes its fp32 tile into the slab ``[mtiles, S, 16 MT, 1280]`` at agent scope (sc1: a reader
on any XCD sees it), drains its stores and takes a ticket on its (M tile, head) counter; the last of the head's
S * 128 / (16 WN NG) workgroups resets the counter and runs the epilogue of the head: one wave per row, lane l
holding columns 2l, 2l + 1 (an interleaved RoPE pair): the S partials summed in split order and rounded once to
bf16 (the GEMM output), the sum of squares by an xor butterfly, y = (x * rsqrt(ss / 128 + eps)) * w, RoPE in fp32,
one bf16 rounding. No output atomics; the counters reset themselves.

``dist`` (head-wide tiles) reduces in every workgroup instead of the last one. The S workgroups of an (M tile, head) are
its K splits and have consecutive ids (in SPX mode with S = 8, one per XCD), so each XCD reads one K range of W and x;
only locality depends on that map. Each stores its partial as above, waits for the stores and counts itself with a
returning system-scope add, which is also its first poll; thread 0 polls until all S have counted. Split j then sums row
chunk j (16 MT / S rows) over the S partials in split order and runs the epilogue for it; the chunk's pos / slot loads
issue before the mainloop, its cos / sin loads in K stage ``CS_STAGE``. Once its partial loads are issued each workgroup
counts itself again; the one that reads 2S - 1 resets the counter to 0 with an atomic exchange.

The wait needs the S workgroups of the oldest unfinished tile to become co-resident. Workgroups dispatch in id order; in
SPX mode the ids are dealt round robin to the 8 XCDs, so with S = 8 one free CU per XCD lets a launch progress (a
partition or CU mask with fewer XCDs needs S free slots). A caller breaks this by running beside it (i) a kernel that
keeps every slot of an XCD until this launch, or something waiting on it, completes, or (ii) a kernel that itself needs
co-residency (a grid barrier, a persistent kernel, cross-workgroup waits) whose missing workgroups need the CUs this
launch's waiting splits hold; or by overlapping two launches that share a workspace (``host._workspace``: one per device
and stream; a graph uses its capture stream's). Serial launches and graph replays on one stream are safe.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}
N, K, D = 1280, 8192, 128
NQ = 8
HEADS = N // D
NT = 0x2
SC1 = 0x10
CNT_STRIDE = 32
KB = 128
LDS_MAX = 160 * 1024
PREFETCH_STEPS = 8
CS_STAGE = 1


def _raw(v):
    return v.ir_value() if not isinstance(v, ir.Value) and hasattr(v, "ir_value") else v


def _lds_ptr(byte_addr):
    return _llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _atomic_add(addr, v):
    """Returning scalar global RMW by one active lane (the ticket)."""
    low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int64(addr).to(fx.Int32)))
    high = fx.Int32(fx.rocdl.readfirstlane(T.i32, (fx.Int64(addr) >> 32).to(fx.Int32)))
    pointer = (low.to(fx.Uint32).to(fx.Uint64) | (high.to(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Int64)
    inc = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(v)))
    return fx.Int32(_llvm.inline_asm(
        T.i32, [fx.as_ir_value(inc), fx.as_ir_value(pointer)], "s_atomic_add $0, $2, 0 glc\n\ts_waitcnt lgkmcnt(0)",
        "=s,0,s,~{memory}", has_side_effects=True, is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT))


def _atomic_agent(op, addr, value):
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), fx.Int64(addr))
    return fx.Int32(_llvm.AtomicRMWOp(op, ptr.llvm_ptr, fx.Int32(value).ir_value(), _llvm.AtomicOrdering.monotonic,
                                      syncscope="agent", alignment=4).result)


def _count(addr, v):
    """Thread 0's returning system-scope (sc1) add of ``v`` at ``addr`` (the other lanes' out-of-range offset drops
    theirs)."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                                         [_raw(fx.Int32(v)), _raw(rsrc), _raw(off), _raw(fx.Int32(0)),
                                          _raw(fx.Int32(SC1))], [], []))


@flyc.jit
def _await(addr, need, got):
    """Thread 0 spins from its first read ``got`` until the counter at ``addr`` reaches ``need`` (every producer
    stored its partial write-through, then counted); the workgroup waits at a barrier. No acquire fence: the partials
    are first read after the wait, with sc1 loads that skip L1, and the producers' write-through stores invalidate
    other XCDs' L2 copies, so no ``buffer_inv sc1`` is needed."""
    if fx.thread_idx.x == 0:
        while got < need:
            fx.rocdl.s_sleep(2)
            got = _atomic_agent(_llvm.AtomicBinOp.add, addr, 0)
    fx.gpu.barrier()


def _barrier():
    _llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)


def _bf16_round(x):
    """fp32 -> RNE bf16 -> fp32."""
    h = fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(x)), fx.as_ir_value(fx.Float32(0.0))))
    return (h << 16).bitcast(fx.Float32)


def _pack_bf16(a, b):
    """Two fp32 -> RNE bf16 pair (a low) as an i32."""
    return fx.Int32(fx.rocdl.cvt_pk_bf16_f32(fx.as_ir_value(fx.Float32(a)), fx.as_ir_value(fx.Float32(b))))


def _e4m3x2(a, b):
    """Two fp32 -> e4m3 bytes 0 (a) and 1 (b) of an i32 (v_cvt_scalef32_pk_fp8_f32, scale 1, RNE, saturating)."""
    v2i16 = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    res = _llvm.call_intrinsic(
        v2i16, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [_llvm.bitcast(v2i16, fx.as_ir_value(fx.Int32(0))), fx.as_ir_value(fx.Float32(a)),
         fx.as_ir_value(fx.Float32(b)), fx.as_ir_value(fx.Float32(1.0)), fx.Boolean(False).ir_value()], [], [])
    return fx.Int32(_llvm.bitcast(T.i32, res))


def _gptr(addr):
    return _llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), _raw(fx.Int64(addr)))


def _f32_at(addr):
    f32p = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.Float32(fx.inttoptr(f32p, fx.Int64(addr))[0])


def slab_floats(mt: int, s: int, mtiles: int) -> int:
    return mtiles * s * 16 * mt * N


DUMMY_OFF = 64 * 1024  # bytes into the counter buffer: 256 scratch bytes that masked-off epilogue stores write


def counter_words(mtiles: int) -> int:
    assert mtiles * HEADS * CNT_STRIDE * 4 <= DUMMY_OFF, mtiles
    return DUMMY_OFF // 4 + 64


@launcher
def compile_qkv_norm_rope_insert(mt: int, nwn: int, nwk: int, ng: int, s: int, depth: int, ring: int, sliding: bool,
                                 block_size: int, dist: bool = False):
    """``sliding``: RoPE and a bf16 cache; else no RoPE and an e4m3 cache. ``dist``: the distributed reduction of
    head-wide tiles (module docstring)."""
    n, k = N, K
    assert (D // 16) % (nwn * ng) == 0 and k % (KB * s * nwk) == 0, (nwn, ng, s, nwk)
    nw = nwn * nwk
    NB = k // (KB * s)
    NBK = NB // nwk
    NSTEP = NBK * 4
    KS = k // s
    NGT = n // 16
    NTILES = NGT // (nwn * ng)
    TPH = (D // 16) // (nwn * ng)
    TARGET = TPH * s
    PER = NTILES * s
    R = max(2, min(ring, NBK + 1))
    XD = 4 * mt
    XDT = nwk * XD
    XPW = (XDT + nw - 1) // nw
    XSLOT = 4096 * mt
    SLOT = nwk * XSLOT
    UN = nwn * ng * mt
    UPT = (UN * 64 + 64 * nw - 1) // (64 * nw)
    RT = 16 * mt
    LDS = max(R * SLOT, nwk * UN * 1024 if nwk > 1 else 0)
    D_ = min(depth, NSTEP)
    assert LDS + 16 <= LDS_MAX and 64 * nw <= 1024 and (XPW * (R - 1) + D_ * ng) <= 63, (LDS, XPW, D_, ng)
    CH = RT // s
    SD = (CH + 2 * nw - 1) // (2 * nw)
    assert not dist or (TPH == 1 and RT % s == 0 and NBK > CS_STAGE + 2), (TPH, RT, s, NBK)
    name = (f"bf16_qkv_norm_rope_insert_n{n}_k{k}_mt{mt}_wn{nwn}_wk{nwk}_ng{ng}_s{s}_d{D_}_r{R}_"
            f"{'swa' if sliding else 'global'}_p{block_size}{'_dist' if dist else ''}")

    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]
        flag: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[64 * nw, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_slab: fx.Int64, arg_cnt: fx.Int64,
               i32_m: fx.Int32, arg_pos: fx.Int64, arg_slot: fx.Int64, arg_cs: fx.Int64, arg_qw: fx.Int64,
               arg_kw: fx.Int64, arg_kc: fx.Int64, arg_vc: fx.Int64, arg_ks: fx.Int64, arg_vs: fx.Int64,
               i64_blk_b: fx.Int64, i32_tok_b: fx.Int32, i32_nsl: fx.Int32, f32_eps: fx.Float32):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        wn = wave % nwn
        wk = wave // nwn
        l16, g4 = lane % 16, lane // 16
        mtile = bid // PER
        b8 = bid % PER
        ntile = b8 // s
        sp = b8 % s
        head = ntile // TPH
        m0 = mtile * RT

        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (k * 2))
        wr = buffer_ops.create_buffer_resource_from_addr(arg_w, num_records_bytes=n * k * 2)
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))

        gg = [(ntile * nwn + wn) * ng + gi for gi in range_constexpr(ng)]
        w_off = [(gg[gi] * (k // 32) + sp * (KS // 32) + wk * 4) * 256 + lane * 4 for gi in range_constexpr(ng)]

        x_src, x_dst, x_blk = [], [], []
        for q in range_constexpr(XPW):
            j = wave + q * nw
            j = (j < XDT).select(j, fx.Int32(XDT - 1))
            kk = j // XD
            jj = j % XD
            rl = jj * 4 + lane // 16
            row = m0 + rl
            row = (row < i32_m).select(row, i32_m - 1)
            piece = (lane % 16) ^ (rl % 16)
            x_src.append(row * (k * 2) + sp * (KS * 2) + piece * 16)
            x_dst.append(kk * XSLOT + jj * 1024)
            x_blk.append(fx.Int32(fx.rocdl.readfirstlane(T.i32, kk * 256)))

        aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)
        log = []

        def _sb():
            fx.rocdl.sched_barrier(0)

        def issue_x(r):
            for q in range_constexpr(XPW):
                d = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (r % R) * SLOT + x_dst[q]))
                lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(d)))
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    xr, lp, fx.Int32(16).ir_value(), fx.Int32(x_src[q]).ir_value(),
                    fx.Int32(x_blk[q] + r * nwk * 256).ir_value(), fx.Int32(0).ir_value(), aux=aux_x)
                log.append(("x", r))
            _sb()

        wkw = dict(vec_width=4, dtype=fx.Int32, cache_modifier=NT)
        wregs = {}

        def issue_w(t):
            r, j = t // 4, t % 4
            wregs[t] = [buffer_ops.buffer_load(wr, w_off[gi], soffset_bytes=(r * nwk * 4 + j) * 1024, **wkw)
                        for gi in range_constexpr(ng)]
            for _ in range_constexpr(ng):
                log.append(("w", t))
            _sb()

        rd_off = [[(mi * 16 + l16) * 256 + ((j * 4 + g4) ^ l16) * 16 for mi in range_constexpr(mt)]
                  for j in range_constexpr(4)]
        rd_base = wk * XSLOT

        def read_x(r, j):
            return [Vec(_llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + (r % R) * SLOT + rd_base + rd_off[j][mi]),
                                   alignment=16)) for mi in range_constexpr(mt)]

        def wait_x(r):
            last = max(i for i, e in enumerate(log) if e == ("x", r))
            fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=min(63, len(log) - 1 - last))

        acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(mt)] for _ in range_constexpr(ng)]

        if const_expr(dist):
            dmeta = _meta(arg_pos, arg_slot, i32_nsl, i32_m, m0 + sp * CH, CH, head, wave, lane, 0, SD)
            _sb()
        for r in range_constexpr(min(R - 1, NBK)):
            issue_x(r)
        for t in range_constexpr(D_):
            issue_w(t)
        for r in range_constexpr(NBK):
            wait_x(r)
            _barrier()
            _sb()
            if r + R - 1 < NBK:
                issue_x(r + R - 1)
            if const_expr(dist and sliding and r == CS_STAGE):
                _cos_sin(arg_cs, dmeta, lane)
                log.extend([("c", r)] * (2 * SD))
                _sb()
            xv = read_x(r, 0)
            _sb()
            for j in range_constexpr(4):
                t = r * 4 + j
                if t + D_ < NSTEP:
                    issue_w(t + D_)
                xn = read_x(r, j + 1) if j < 3 else None
                _sb()
                wv = wregs.pop(t)
                for gi in range_constexpr(ng):
                    for mi in range_constexpr(mt):
                        acc[gi][mi] = Vec(fx.rocdl.mfma_f32_16x16x32_bf16(
                            Vec.make_type(4, fx.Float32),
                            [Vec(wv[gi]).bitcast(fx.BFloat16), xv[mi].bitcast(fx.BFloat16), acc[gi][mi], 0, 0, 0]))
                _sb()
                xv = xn

        # (fp32 x4 of columns nn..nn+3, tile row rl, live)
        tiles = []
        if const_expr(nwk == 1):
            for gi in range_constexpr(ng):
                nn = gg[gi] * 16 + g4 * 4
                for mi in range_constexpr(mt):
                    rl = mi * 16 + l16
                    tiles.append((acc[gi][mi], nn, rl, (m0 + rl) < i32_m))
        else:
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _barrier()
            for gi in range_constexpr(ng):
                for mi in range_constexpr(mt):
                    p = _lds_ptr(lds_base + ((wk * UN + (wn * ng + gi) * mt + mi) * 64 + lane) * 16)
                    _llvm.store(acc[gi][mi], p, alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            _barrier()
            for u in range_constexpr(UPT):
                idx = tx + u * (64 * nw)
                ui = idx // 64
                ln = idx % 64
                ok = ui < UN
                uis = ok.select(ui, fx.Int32(0))
                tot = Vec.filled(4, 0.0, fx.Float32)
                for w in range_constexpr(nwk):
                    p = _lds_ptr(lds_base + ((w * UN + uis) * 64 + ln) * 16)
                    tot = tot + Vec(_llvm.load(T.vec(4, T.f32), p, alignment=16))
                g_u = ntile * nwn * ng + uis // mt
                nn = g_u * 16 + (ln // 16) * 4
                rl = (uis % mt) * 16 + ln % 16
                tiles.append((tot, nn, rl, ok & ((m0 + rl) < i32_m)))

        sr = buffer_ops.create_buffer_resource_from_addr(arg_slab, num_records_bytes=0x7FFFFFF0)
        if const_expr(dist):
            for tot, nn, rl, live in tiles:
                buffer_ops.buffer_store(tot, sr, ((mtile * s + sp) * RT + rl) * N + nn, mask=live, cache_modifier=SC1)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            tcnt = arg_cnt + fx.Int64(mtile * HEADS + head) * (CNT_STRIDE * 4)
            _await(tcnt, TARGET, _count(tcnt, 1) + 1)
            dep = _epilogue(arg_out, arg_pos, arg_slot, arg_cs, arg_qw, arg_kw, arg_kc, arg_vc, arg_ks, arg_vs,
                            i64_blk_b, i32_tok_b, i32_nsl, f32_eps, i32_m, sr, mtile, head, wave, lane, SD, dmeta,
                            arg_cnt + DUMMY_OFF, tcnt)
            if tx == 0:
                if dep == 2 * TARGET - 1:
                    _atomic_agent(_llvm.AtomicBinOp.xchg, tcnt, 0)
        else:
            steps = (RT + 2 * nw - 1) // (2 * nw)
            pre = steps <= PREFETCH_STEPS
            meta = _cos_sin(arg_cs, _meta(arg_pos, arg_slot, i32_nsl, i32_m, m0, RT, head, wave, lane, 0, steps),
                            lane) if pre else None
            for tot, nn, rl, live in tiles:
                buffer_ops.buffer_store(tot, sr, ((mtile * s + sp) * RT + rl) * N + nn, mask=live, cache_modifier=SC1)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                cnt = arg_cnt + fx.Int64(mtile * HEADS + head) * (CNT_STRIDE * 4)
                old = _atomic_add(cnt, fx.Int32(1))
                last = old == (TARGET - 1)
                if last:
                    _atomic_add(cnt, fx.Int32(-TARGET))
                smem.flag.ptr[0] = last.select(fx.Int32(1), fx.Int32(0))
            fx.gpu.barrier()
            if fx.Int32(smem.flag.ptr[0]) == 1:
                _epilogue(arg_out, arg_pos, arg_slot, arg_cs, arg_qw, arg_kw, arg_kc, arg_vc, arg_ks, arg_vs,
                          i64_blk_b, i32_tok_b, i32_nsl, f32_eps, i32_m, sr, mtile, head, wave, lane, steps, meta,
                          arg_cnt + DUMMY_OFF)

    def _meta(arg_pos, arg_slot, i32_nsl, i32_m, m0, nr, head, wave, lane, b0, b1):
        """Per step of the epilogue: [row, live, pos, insert, slot] of this lane's row of rows m0 .. m0 + nr - 1."""
        posr = buffer_ops.create_buffer_resource_from_addr(arg_pos, num_records_bytes=i32_m * 8)
        slr = buffer_ops.create_buffer_resource_from_addr(arg_slot, num_records_bytes=i32_nsl * 8)
        half = lane // 32
        is_kv = head >= NQ
        out = []
        for b in range_constexpr(b0, b1):
            rl = (b * nw + wave) * 2 + half
            row = m0 + rl
            live = (rl < nr) & (row < i32_m)
            rowc = live.select(row, fx.Int32(0))
            ins = live & is_kv & (row < i32_nsl)
            slot = fx.Int32(buffer_ops.buffer_load(slr, rowc * 2, vec_width=1, dtype=fx.Int32, mask=ins))
            p = fx.Int32(buffer_ops.buffer_load(posr, rowc * 2, vec_width=1, dtype=fx.Int32)) if sliding else None
            out.append([row, live, p, ins, slot])
        return out

    def _cos_sin(arg_cs, meta, lane):
        """Replaces each step's pos by the (cos, sin) of the lane's two RoPE pairs (sliding layers)."""
        if const_expr(sliding):
            c4 = lane % 32
            for mr in meta:
                a = arg_cs + fx.Int64(mr[2]) * (D * 4) + fx.Int64(c4 * 8)
                mr[2] = (Vec(_llvm.load(T.vec(2, T.f32), _gptr(a), alignment=8)),
                         Vec(_llvm.load(T.vec(2, T.f32), _gptr(a + D * 2), alignment=8)))
        return meta

    def _weights(arg_qw, arg_kw, arg_ks, arg_vs, head, lane):
        """The head's norm weights of the lane's columns and, on global layers, its cache scale."""
        is_q = head < NQ
        is_v = head == NQ + 1
        c4 = lane % 32
        wrs = buffer_ops.create_buffer_resource_from_addr(is_q.select(arg_qw, arg_kw), num_records_bytes=D * 4)
        nwv = Vec(buffer_ops.buffer_load(wrs, c4 * 4, vec_width=4, dtype=fx.Float32))
        sc = None
        if const_expr(not sliding):
            sck = _f32_at(arg_ks)
            scv = _f32_at(arg_vs)
            sc = is_v.select(scv, sck)
        return nwv, sc

    def _epilogue(arg_out, arg_pos, arg_slot, arg_cs, arg_qw, arg_kw, arg_kc, arg_vc, arg_ks, arg_vs, i64_blk_b,
                  i32_tok_b, i32_nsl, f32_eps, i32_m, sr, mtile, head, wave, lane, steps, meta, arg_dummy,
                  count=None):
        """Two rows a wave per step (lane l: row l // 32, columns 4 (l % 32) .. + 3). With ``count`` (a counter's
        address) the workgroup counts itself there once the first partial loads are issued, the norm weights load
        after those loads, and the count's old value is returned."""
        m0 = mtile * RT
        outr = buffer_ops.create_buffer_resource_from_addr(arg_out, num_records_bytes=i32_m * (N * 2))
        is_v = head == NQ + 1
        c4 = lane % 32
        nwv, sc = _weights(arg_qw, arg_kw, arg_ks, arg_vs, head, lane) if count is None else (None, None)
        dep = None
        ch = steps if meta is not None else max(1, min(steps, 64 // s))
        for b0 in range_constexpr(0, steps, ch):
            b1 = min(steps, b0 + ch)
            mrows = meta[b0:b1] if meta is not None else \
                _cos_sin(arg_cs, _meta(arg_pos, arg_slot, i32_nsl, i32_m, m0, RT, head, wave, lane, b0, b1), lane)
            rows = []
            for b in range_constexpr(b0, b1):
                row, live, cs, ins, slot = mrows[b - b0]
                rl = row - m0
                parts = [Vec(buffer_ops.buffer_load(sr, ((mtile * s + q) * RT + rl) * N + head * D + c4 * 4,
                                                    vec_width=4, dtype=fx.Float32, mask=live, cache_modifier=SC1))
                         for q in range_constexpr(s)]
                rows.append((row, live, parts, cs, ins, slot))
            if count is not None and b0 == 0:
                dep = _count(count, 1)
                nwv, sc = _weights(arg_qw, arg_kw, arg_ks, arg_vs, head, lane)
            for row, live, parts, cs, ins, slot in rows:
                x = []
                for e in range_constexpr(4):
                    a = fx.Float32(0.0)
                    for q in range_constexpr(s):
                        a = a + fx.Float32(parts[q][e])
                    x.append(_bf16_round(a))
                ss = (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3])
                for sh in range_constexpr(5):
                    ss = ss + ss.shuffle_xor(16 >> sh, 64)
                rstd = fx.Float32(_rocdl_ods.rsq(T.f32, fx.as_ir_value(ss * fx.Float32(1.0 / D) + f32_eps)))
                y = [(x[e] * rstd) * fx.Float32(nwv[e]) for e in range_constexpr(4)]
                if const_expr(sliding):
                    z = []
                    for p in range_constexpr(2):
                        c = fx.Float32(cs[0][p])
                        sn = fx.Float32(cs[1][p])
                        z.append(y[2 * p] * c - y[2 * p + 1] * sn)
                        z.append(y[2 * p + 1] * c + y[2 * p] * sn)
                    y = z
                o = [is_v.select(x[e], y[e]) for e in range_constexpr(4)]
                pk = Vec.from_elements([_pack_bf16(o[0], o[1]), _pack_bf16(o[2], o[3])], fx.Int32)
                buffer_ops.buffer_store(pk, outr, row * (N // 2) + head * (D // 2) + c4 * 2, mask=live)
                ok = ins & (slot >= 0)
                sl = ok.select(slot, fx.Int32(0))
                base = is_v.select(arg_vc, arg_kc) + fx.Int64(sl // block_size) * i64_blk_b + \
                    fx.Int64((sl % block_size) * i32_tok_b)
                if const_expr(sliding):
                    a = ok.select(base + fx.Int64(c4 * 8), arg_dummy + fx.Int64(c4 * 8))
                    _llvm.store(fx.as_ir_value(pk), _gptr(a), alignment=8)
                else:
                    v0 = (fx.Int32(pk[0]) << 16).bitcast(fx.Float32) / sc
                    v1 = (fx.Int32(pk[0]) & -65536).bitcast(fx.Float32) / sc
                    v2 = (fx.Int32(pk[1]) << 16).bitcast(fx.Float32) / sc
                    v3 = (fx.Int32(pk[1]) & -65536).bitcast(fx.Float32) / sc
                    lo = _e4m3x2(v0, v1) & 0xFFFF
                    hi = _e4m3x2(v2, v3) << 16
                    a = ok.select(base + fx.Int64(c4 * 4), arg_dummy + fx.Int64(c4 * 4))
                    _llvm.store(fx.as_ir_value(lo | hi), _gptr(a), alignment=4)
        return dep

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_out: fx.Int64, arg_slab: fx.Int64, arg_cnt: fx.Int64,
               i32_m: fx.Int32, arg_pos: fx.Int64, arg_slot: fx.Int64, arg_cs: fx.Int64, arg_qw: fx.Int64,
               arg_kw: fx.Int64, arg_kc: fx.Int64, arg_vc: fx.Int64, arg_ks: fx.Int64, arg_vs: fx.Int64,
               i64_blk_b: fx.Int64, i32_tok_b: fx.Int32, i32_nsl: fx.Int32, f32_eps: fx.Float32,
               i32_mtiles: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_out, arg_slab, arg_cnt, i32_m, arg_pos, arg_slot, arg_cs, arg_qw, arg_kw, arg_kc,
               arg_vc, arg_ks, arg_vs, i64_blk_b, i32_tok_b, i32_nsl, f32_eps).launch(
            grid=(PER * i32_mtiles, 1, 1), block=(64 * nw, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
