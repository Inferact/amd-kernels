# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sliding-window verify attention over bf16 K / V pages, 8 query heads per KV head (FlyDSL, gfx950).

Every request has ``ql`` query rows at the end of its sequence; row t at position p sees the keys
``p - window < k <= p`` (causal) of one KV head, stored per token as 128 bf16 K then 128 bf16 V.

The (row, head) pairs of a request are the MFMA N dimension: column tile j (16 columns) holds rows 2 j and 2 j + 1,
8 heads each, so 7 / 8 rows take 4 tiles and 9 rows 5. A workgroup is one (request, KV head, column group of ``cg``
tiles, split); its waves split the request's window in 32-key chunks (chunk c to wave c mod (``splits`` x waves)).
A wave step is one chunk for the group's tiles:

  S^T = K Q^T      v_mfma_f32_16x16x32_bf16, A = K (16 keys x 32 dims), B = Q^T (32 dims x 16 columns)
  online softmax   fp32, keys 8 g .. 8 g + 7 of the chunk in lane group g
  O^T += V^T P^T   A = V^T (16 dims x 32 keys), B = P^T straight from S^T

Lane (n, g) of K tile st holds key 8 (n // 4) + 4 st + n % 4, dims 32 ks + 8 g .. + 8 at k-step ks (Q^T the same), so its S^T outputs are keys 8 g .. 8 g + 7 of column n:
P^T's operand. Its V^T operand of d-tile dt is dim 8 n + dt of keys 8 g .. 8 g + 7, a 16-bit transpose (v_perm) of
the 16-byte V loads of those keys; its O^T outputs are dims 32 g .. 32 g + 31 of column n, stored as 16-byte runs.
A wave issues the loads of all its chunks (at most ``ceil(chunks / (splits x waves))``) before it computes the first:
K goes to LDS by buffer_load ... lds DMA (lane-linear, so every load instruction reads whole 128-byte lines; the
16-byte pieces of token t are XOR-swizzled by ``_kswz(t)`` so the K-operand ds_read_b128 are conflict-free), V to
registers (each load reads 256 contiguous bytes of 4 tokens). Each chunk then waits with an explicit vmcnt for its own
loads only; the DMA and the LDS reads carry disjoint alias scopes, else LLVM drains every DMA before the first LDS
read. A wave without its i-th chunk loads its first chunk again (same bytes, same slot) and skips the compute. O is
rescaled only when a column's running max grows; only the window's edge chunks are masked.

The waves' (max, sum, O) meet in LDS; tile j is merged by wave j mod waves. With ``splits`` > 1 each workgroup
leaves its merged O, max and sum per tile in a scratch row and the last split of the (request, KV head, column
group) to arrive (a ticket) combines them in split order, so the result does not depend on arrival order.
Numerics: bf16 Q and K, fp32 scores, exp2 softmax in fp32, P rounded to bf16, fp32 accumulation, bf16 output.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

D = 128
HG = 8
TOK_E = 2 * D  # bf16 elements per (token, KV head): K then V
TOK_B = 2 * TOK_E
CH = 32  # keys per chunk
NDT = D // 16
NKS = D // 32
PART_U = NDT + 1  # 16-byte units per (split, tile, lane) partial: O (NDT), (max, sum, 0, 0)
# The split partials must reach the combining workgroup and the XCDs' L2s are not coherent: with ``xcds`` the splits
# of a (request, column group) run on one XCD (workgroup w on XCD w % xcds), else they go through agent scope (sc1).
AGENT_SCOPE = 0x10
PRELOAD_HINTS = {"llvm_options": {"amdgpu-kernarg-preload": True, "amdgpu-kernarg-preload-count": 16}}
LOG2E = 1.4426950409


def chunks_max(window: int, ql: int) -> int:
    """Most 32-key chunks a request's keys (window - 1 + ql of them, any alignment) span."""
    return (window - 1 + ql + CH - 1) // CH + 1


def _global_i32_ptr(addr_i64):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _permlane_swap(op, d_a, d_b):
    pair_ty = _ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return fx.Int32(_llvm.extractvalue(T.i32, res, [0])), fx.Int32(_llvm.extractvalue(T.i32, res, [1]))


def _maxf_nn(a, b):
    """v_max_f32 with nnan (no canonicalizing v_max x, x, x on the inputs)."""
    nnan = _ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=nnan).result)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE), ``a`` low, as a native fptrunc (LLVM sees its hazards)."""
    return fx.Int32(
        Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
    )


def _mfma(a4, b4, acc):
    """v_mfma_f32_16x16x32_bf16: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i], gets D[4q + e][i]."""
    a = Vec(a4).bitcast(fx.BFloat16)
    b = Vec(b4).bitcast(fx.BFloat16)
    return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]))


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _perm(hi, lo, sel):
    """v_perm_b32: byte i of the result is byte sel_i of (hi:lo), 0-3 = lo."""
    return fx.Int32(_rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


_AA = {}


def _alias_scopes():
    """(DMA write scope, LDS read scope) of one alias domain."""
    ctx = _ir.Context.current
    key = id(ctx)
    if key not in _AA:
        ctx.allow_unregistered_dialects = True
        m = _ir.Module.parse(
            '#dom = #llvm.alias_scope_domain<id = distinct[0]<>, description = "lds">\n'
            '#sw = #llvm.alias_scope<id = distinct[1]<>, domain = #dom, description = "dma">\n'
            '#sr = #llvm.alias_scope<id = distinct[2]<>, domain = #dom, description = "rd">\n'
            '"test.op"() {w = [#sw], r = [#sr]} : () -> ()',
            ctx,
        )
        op = m.body.operations[0]
        _AA.clear()
        _AA[key] = (op.attributes["w"], op.attributes["r"])
    return _AA[key]


def _lds_ptr(addr):
    return _llvm.IntToPtrOp(_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(addr))).result


def _dma16(rsrc, lds_addr, voff):
    """``buffer_load_dwordx4 ... lds``: 16 bytes per lane at byte ``voff`` of ``rsrc`` into LDS at the wave-uniform
    ``lds_addr`` + 16 x lane."""
    w_, r_ = _alias_scopes()
    fx.rocdl.raw_ptr_buffer_load_lds(rsrc, _lds_ptr(lds_addr), fx.Int32(16), fx.Int32(voff), fx.Int32(0),
                                     fx.Int32(0), aux=0, alias_scopes=w_, noalias_scopes=r_)


def _lds_read4(addr):
    w_, r_ = _alias_scopes()
    return Vec(_llvm.LoadOp(T.vec(4, T.i32), _lds_ptr(addr), alignment=16, alias_scopes=r_,
                            noalias_scopes=w_).result)


def _lds_ptr_store(vec, addr):
    _llvm.StoreOp(fx.as_ir_value(Vec(vec)), _lds_ptr(addr), alignment=16)


def _kswz(t):
    """The XOR on the 16-byte piece index of chunk token t (0..31) in LDS: distinct over the 16 tokens of a K tile."""
    return (t % 16) ^ (4 * ((t // 16) % 2))


def _global_atomic_add(addr_i64, value):
    """``old = *addr; *addr += value`` on a global i32 (agent scope, relaxed): the split ticket."""
    return fx.Int32(
        _llvm.AtomicRMWOp(
            _llvm.AtomicBinOp.add,
            _global_i32_ptr(addr_i64).llvm_ptr,
            fx.Int32(value).ir_value(),
            _llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _realtime():
    return fx.Int32(fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], [])))


@launcher
def compile_swa_decode_bf16kv(ql: int, splits: int, window: int, causal: bool, block_size: int, cg: int,
                              waves: int, xcds: int, timing: int = 0):
    """``ql`` query rows per request (1..9), ``splits`` workgroups per (request, KV head, column group) over the
    window, ``cg`` column tiles per workgroup, ``waves`` per workgroup, ``block_size`` tokens per page (a multiple
    of 32), ``xcds`` > 0: workgroup w runs on XCD w % xcds and a request's workgroups share one XCD. ``timing``: a
    device address; each wave stores s_memrealtime stamps at its phase ends there (16 int32 per wave, profiling
    only: the stamps wait for the memory operations in flight)."""
    QL, S, W, BS, CG, NW, XCDS = ql, splits, window, block_size, cg, waves, xcds
    assert 1 <= QL <= 9 and S >= 1 and NW >= 1 and BS % CH == 0 and CG >= 1
    NT = (QL * HG + 15) // 16
    NCG = (NT + CG - 1) // CG
    NWT = S * NW
    MAXC = (chunks_max(W, QL) + NWT - 1) // NWT  # chunks per wave at most

    def w_max_slot(it):
        """Whether every wave's slot w + NW it exists (no clamp needed)."""
        return NW * it + NW - 1 < SLOTS
    PART_SCOPE = 0 if XCDS else AGENT_SCOPE
    TS = timing
    name = ("t_" if TS else "") + (f"swa_decode_bf16kv_gqa8_d128_r{QL}_s{S}_w{W}_p{BS}_g{CG}_n{NW}" + ("_c" if causal else "")
            + (f"_x{XCDS}" if XCDS else ""))

    # K slots: WG-local chunk w + NW i of wave w (only those a request can have); the O merge reuses them
    CHM = chunks_max(W, QL)
    SLOTS = 1 + max(w_ + NW * i for sp in range(S) for w_ in range(NW) for i in range(MAXC)
                    if sp * NW + w_ + NWT * i < CHM)
    KSLOT = CH * D * 2
    TILE_O = NDT * 64 * 16  # one wave's O of one tile
    MR = max(1, min(CG, (128 * 1024) // (NW * TILE_O)))  # tiles per merge round
    Q_OFF = SLOTS * KSLOT
    ML_BYTES = NW * CG * 2 * 64 * 4
    # Q^T operands in LDS (shared by the waves) instead of registers, where they fit
    QLDS = CG >= 3 and Q_OFF + CG * NKS * 64 * 16 + ML_BYTES + 16 <= 160 * 1024
    Q_BYTES = CG * NKS * 64 * 16 if QLDS else 0
    LDS_I32 = max(Q_OFF + Q_BYTES, NW * MR * TILE_O) // 4

    @fx.struct
    class Shared:
        o: fx.Array[fx.Int32, LDS_I32, 16]
        ml: fx.Array[fx.Float32, NW * CG * 2 * 64]
        ticket: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_head_b: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        arg_seq: fx.Int64,
        arg_qsl: fx.Int64,
        arg_bt: fx.Int64,
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_rows: fx.Int32,
        f32_c: fx.Float32,
        i32_q_s: fx.Int32,  # q row stride (elements)
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        stamps = []

        def stamp(wait=True):
            if const_expr(TS):
                if const_expr(wait):
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                stamps.append(_realtime())

        stamp(False)
        tx = fx.thread_idx.x
        bx, kvh = fx.block_idx.x, fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        if const_expr(XCDS > 0):
            # grid.x = ceil(requests x column groups / XCDS) x XCDS x S: the S splits of a (request, column group)
            # share an XCD
            slot = bx // XCDS
            grp = (slot // S) * XCDS + bx % XCDS
            split = slot % S
        else:
            grp = bx // S
            split = bx % S
        req = grp // NCG
        cgi = grp % NCG
        req_ok = req < i32_reqs
        reqc = req_ok.select(req, fx.Int32(0))
        seq_p = _global_i32_ptr(arg_seq)
        qsl_p = _global_i32_ptr(arg_qsl)
        bt = _global_i32_ptr(arg_bt)
        neg_inf = fx.Float32(float("-inf"))
        c = f32_c

        # one vector load for the three (lane 0: the length, lanes 1, 2: the query starts): scalar loads of them go
        # out in two round trips
        meta_addr = (lane == 0).select(arg_seq + fx.Int64(reqc) * 4, arg_qsl + fx.Int64(reqc + lane - 1) * 4)
        meta = fx.Int32(_global_i32_ptr((lane < 3).select(meta_addr, arg_seq))[0])
        seq_len = fx.Int32(fx.rocdl.readlane(T.i32, meta, 0))
        q0 = fx.Int32(fx.rocdl.readlane(T.i32, meta, 1))
        q1 = fx.Int32(fx.rocdl.readlane(T.i32, meta, 2))
        fx.rocdl.sched_barrier(0)  # the page-id load right after the lengths, ahead of the kernarg tail's wait
        qlen = req_ok.select(q1 - q0, fx.Int32(0))
        qlen = (qlen > QL).select(fx.Int32(QL), qlen)
        qlen = (seq_len < qlen).select(fx.Int32(0), qlen)  # graph padding: no keys, nothing written
        ctx = seq_len - qlen
        k_lo = ctx - (W - 1)
        k_lo = (k_lo < 0).select(fx.Int32(0), k_lo)
        c_first = k_lo // CH
        n_ch = (qlen > 0).select((seq_len + (CH - 1)) // CH - c_first, fx.Int32(0))
        gw = split * NW + w
        n_my = (n_ch > gw).select((n_ch - gw + (NWT - 1)) // NWT, fx.Int32(0))
        n_my = fx.Int32(fx.rocdl.readfirstlane(T.i32, n_my))
        stamp()

        # lane l: the page of this wave's chunk l
        my_c = c_first + gw + lane * NWT
        lane_ok = lane < n_my
        blk = (my_c * CH) // BS
        pg_lane = fx.Int32(bt[reqc * i32_bt_s + lane_ok.select(blk, fx.Int32(0))])
        pg_lane = lane_ok.select(pg_lane, fx.Int32(0))
        stamp()
        head_off = kvh * i32_head_b

        lds_base = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptrtoint(smem.o.ptr))))
        # DMA lane l of instruction r writes chunk token 4 r + l // 16, piece l % 16 (swizzled source piece)
        dma_tok = [4 * r + lane // 16 for r in range_constexpr(8)]
        dma_off = [(dma_tok[r] * TOK_E) * 2 + 16 * ((lane % 16) ^ _kswz(dma_tok[r])) for r in range_constexpr(8)]

        def slot_of(it):
            if const_expr(w_max_slot(it)):
                return w + NW * it
            return (w + NW * it < SLOTS).select(w + NW * it, w)

        def issue_chunk(it):
            """Chunk ``it`` of this wave (past its count: its chunk 0 again, into chunk 0's slot): K by DMA into the
            chunk's slot, V into 32 registers (keys 8 g + j, dims 8 n ..). Slots at or past the sequence end read
            as zero."""
            ok = fx.Int32(it) < n_my
            itc = ok.select(fx.Int32(it), fx.Int32(0))
            pg = fx.Int32(fx.rocdl.readlane(T.i32, pg_lane, itc))
            cc = c_first + gw + itc * NWT
            tok0 = (cc * CH) % BS
            valid = seq_len - (cc * CH - tok0)
            valid = (valid > BS).select(fx.Int32(BS), valid)
            valid = (valid < 0).select(fx.Int32(0), valid)
            valid = fx.Int32(fx.rocdl.readfirstlane(T.i32, valid))
            pr = buffer_ops.create_buffer_resource_from_addr(
                arg_cache + fx.Int64(pg) * fx.Int64(i32_page_b) + fx.Int64(head_off),
                num_records_bytes=valid * TOK_B,
            )
            slot = ok.select(slot_of(it), w) if it > 0 else w
            sbase = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + slot * KSLOT))
            for r in range_constexpr(8):
                _dma16(pr, sbase + r * 1024, tok0 * TOK_B + dma_off[r])
            raw = []
            for j in range_constexpr(8):
                vd = fx.Vector(buffer_ops.buffer_load(pr, ((tok0 + 8 * g + j) * TOK_E + D + 8 * n) // 2,
                                                      vec_width=4, dtype=fx.Int32))
                raw += [vd[i] for i in range_constexpr(4)]
            return sbase, raw

        k_rows = [8 * (n // 4) + 4 * st + n % 4 for st in range_constexpr(2)]
        k_rd = [[k_rows[st] * (D * 2) + 16 * ((4 * ks + g) ^ _kswz(k_rows[st])) for ks in range_constexpr(NKS)]
                for st in range_constexpr(2)]

        # Q^T operands: tile j (global cgi * CG + j), lane (n, g): row 2 jg + n // 8, head n % 8, dims 32 ks + 8 g ..
        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_q_s) * 2)
        t_lane = [(cgi * CG + j) * 2 + n // 8 for j in range_constexpr(CG)]

        def q_load(j, ks, ln):
            """Rows past the query length read past the buffer's end (zeros): no select waits for the load."""
            t = (cgi * CG + j) * 2 + (ln % 16) // 8
            off = ((q0 + t) * i32_q_s + (kvh * HG + ln % 8) * D + 8 * (ln // 16)) // 2 + 16 * ks
            off = (t < qlen).select(off, i32_rows * i32_q_s // 2)
            return Vec(buffer_ops.buffer_load(qr, off, vec_width=4, dtype=fx.Int32))

        q_base = lds_base + Q_OFF
        qf = []
        q_put = []
        if const_expr(QLDS):
            items = CG * NKS * 64
            for k in range_constexpr((items + 64 * NW - 1) // (64 * NW)):
                item = tx + k * (64 * NW)
                itc = item if (k + 1) * 64 * NW <= items else (item < items).select(item, fx.Int32(items - 1))
                jk = itc // 64
                q_put.append((item, (k + 1) * 64 * NW <= items, q_load(jk // NKS, jk % NKS, itc % 64)))
        else:
            qf = [[q_load(j, ks, lane) for ks in range_constexpr(NKS)] for j in range_constexpr(CG)]

        def q_frag(j, ks):
            if const_expr(QLDS):
                return _lds_read4(q_base + ((j * NKS + ks) * 64 + lane) * 16)
            return qf[j][ks]

        klo = [ctx + t_lane[j] - (W - 1) for j in range_constexpr(CG)]
        khi = [(ctx + t_lane[j] + 1) if causal else seq_len for j in range_constexpr(CG)]
        last_t = (qlen > 0).select(qlen - 1, fx.Int32(0))
        full_lo = ctx + last_t - (W - 1)
        full_hi = (ctx + 1) if causal else seq_len
        zero4 = Vec.filled(4, 0.0, fx.Float32)

        def widen_v(raw):
            """V^T operands vf[dt]: dim 8 n + dt of keys 8 g .. 8 g + 7, bf16 pairs."""
            vw = [[raw[4 * j + i] for i in range_constexpr(4)] for j in range_constexpr(8)]
            vf = []
            for dt in range_constexpr(NDT):
                sel = 0x05040100 if dt % 2 == 0 else 0x07060302
                vf.append(Vec.from_elements(
                    [_perm(vw[2 * p + 1][dt // 2], vw[2 * p][dt // 2], sel) for p in range_constexpr(4)], fx.Int32))
            return vf

        def attend(sbase, raw, k0, m_t, l_t, o_t, first):
            kf = [[_lds_read4(sbase + k_rd[st][ks]) for ks in range_constexpr(NKS)] for st in range_constexpr(2)]
            s_all = [[zero4, zero4] for _ in range_constexpr(CG)]
            for ks in range_constexpr(NKS):
                for j in range_constexpr(CG):
                    s_all[j] = [_mfma(kf[st][ks], q_frag(j, ks), s_all[j][st]) for st in range_constexpr(2)]
            a_all = [[s_all[j][i // 4][i % 4] for i in range_constexpr(8)] for j in range_constexpr(CG)]
            edge = (k0 < full_lo) | (k0 + CH > full_hi)
            if edge:
                key = k0 + 8 * g
                a_all = [[((key + i >= klo[j]) & (key + i < khi[j])).select(a_all[j][i], neg_inf)
                          for i in range_constexpr(8)] for j in range_constexpr(CG)]
            m_n = []
            for j in range_constexpr(CG):
                mx = a_all[j][0]
                for i in range_constexpr(1, 8):
                    mx = _maxf_nn(mx, a_all[j][i])
                m_n.append(_maxf_nn(m_t[j], _xlane4(mx, _maxf_nn) * c))
            grew = m_n[0] > m_t[0]
            for j in range_constexpr(1, CG):
                grew = grew | (m_n[j] > m_t[j])
            m_use = [(m_n[j] == neg_inf).select(fx.Float32(0.0), m_n[j]) for j in range_constexpr(CG)]
            if const_expr(not first):
                if fx.Int64(fx.rocdl.ballot(T.i64, grew)) != fx.Int64(0):
                    alphas = [_exp2(m_t[j] - m_use[j]) for j in range_constexpr(CG)]
                    o_t = [[o_t[j][dt] * Vec.filled(4, alphas[j], fx.Float32) for dt in range_constexpr(NDT)]
                           for j in range_constexpr(CG)]
                    l_t = [l_t[j] * alphas[j] for j in range_constexpr(CG)]
            vf = widen_v(raw)
            l_o = []
            o_o = []
            for j in range_constexpr(CG):
                p = [_exp2(fx.math.fma(x, c, -m_use[j])) for x in a_all[j]]
                ps = p[0]
                for i in range_constexpr(1, 8):
                    ps = ps + p[i]
                l_o.append(l_t[j] + ps)
                pf = Vec.from_elements([_pk_bf16(p[2 * i], p[2 * i + 1]) for i in range_constexpr(4)], fx.Int32)
                o_o.append([_mfma(vf[dt], pf, o_t[j][dt]) for dt in range_constexpr(NDT)])
            return m_n, l_o, o_o

        m_t = [neg_inf for _ in range_constexpr(CG)]
        l_t = [fx.Float32(0.0) for _ in range_constexpr(CG)]
        o_t = [[zero4 for _ in range_constexpr(NDT)] for _ in range_constexpr(CG)]
        fx.rocdl.sched_barrier(0x78F)  # the Q loads before the KV: the Q's waits leave the KV in flight
        chunks = [issue_chunk(it) for it in range_constexpr(MAXC)]
        fx.rocdl.sched_barrier(0x78F)
        if const_expr(QLDS):
            for item, full, qv in q_put:
                if const_expr(full) or item < items:
                    _lds_ptr_store(qv, q_base + item * 16)
            fx.gpu.barrier()
        if const_expr(TS):
            stamps.append(_realtime())
        for it in range_constexpr(MAXC):
            # this chunk's 16 loads are done; the later chunks' stay in flight
            fx.rocdl.s_waitcnt(vmcnt=min(63, 16 * (MAXC - 1 - it)))
            fx.rocdl.sched_barrier(0)
            k0 = (c_first + gw + it * NWT) * CH
            sbase, raw = chunks[it]
            if n_my > it:
                m_t, l_t, o_t = attend(sbase, raw, k0, m_t, l_t, o_t, it == 0)
        stamp()
        fx.gpu.barrier()  # every wave's K reads are done before the O merge reuses the slots

        # every wave's (max, sum, O) into LDS, MR tiles a round; tile j merged by wave j % NW
        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        o_lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, smem.o.ptr), fx.make_layout(NW * MR * NDT * 64 * 4, 1)),
            fx.make_layout(4, 1))
        ml = smem.ml.ptr
        for j in range_constexpr(CG):
            ml[((w * CG + j) * 2) * 64 + lane] = m_t[j]
            ml[((w * CG + j) * 2 + 1) * 64 + lane] = l_t[j]

        def put_round(r0):
            for j in range_constexpr(r0, min(CG, r0 + MR)):
                for dt in range_constexpr(NDT):
                    r_w = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    r_w.store(o_t[j][dt].bitcast(fx.Int32))
                    fx.copy(lds_atom, r_w, fx.slice(o_lds, (None, ((w * MR + j - r0) * NDT + dt) * 64 + lane)))

        outr = buffer_ops.create_buffer_resource_from_addr(
            arg_out, num_records_bytes=fx.Int64(i32_rows) * fx.Int64(i32_H) * (D * 2))

        def store_out(j, acc, inv):
            t = t_lane[j]
            o_row = ((q0 + t) * i32_H + kvh * HG + n % 8) * (D // 2) + g * 16
            for e in range_constexpr(4):
                val = Vec.from_elements(
                    [_pk_bf16(acc[2 * i][e] * inv, acc[2 * i + 1][e] * inv) for i in range_constexpr(4)], fx.Int32)
                buffer_ops.buffer_store(val, outr, o_row + e * 4, mask=t < qlen)

        def merge_tile(j, r0):
            ms = [fx.Float32(ml[((ww * CG + j) * 2) * 64 + lane]) for ww in range_constexpr(NW)]
            big = ms[0]
            for ww in range_constexpr(1, NW):
                big = _maxf_nn(big, ms[ww])
            big_raw = big
            big = (big == neg_inf).select(fx.Float32(0.0), big)
            wt = [fx.Float32(_exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
            l_tot = fx.Float32(0.0)
            for ww in range_constexpr(NW):
                l_tot = l_tot + fx.Float32(ml[((ww * CG + j) * 2 + 1) * 64 + lane]) * wt[ww]
            l_tot = _xlane4(l_tot, lambda x, y: x + y)
            acc = [zero4 for _ in range_constexpr(NDT)]
            for ww in range_constexpr(NW):
                wv = Vec.filled(4, wt[ww], fx.Float32)
                for dt in range_constexpr(NDT):
                    r_c = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(lds_atom, fx.slice(o_lds, (None, ((ww * MR + j - r0) * NDT + dt) * 64 + lane)), r_c)
                    acc[dt] = acc[dt] + Vec(r_c.load()).bitcast(fx.Float32) * wv
            return acc, big_raw, l_tot

        stamp()
        tid = ((req * i32_hkv + kvh) * NCG + cgi)
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
        cnt_addr = arg_cnt + fx.Int64(tid) * 4

        def combine_store(j):
            """Tile j's S partials combined in split order, then stored."""
            us = [((tid * S + sp) * CG + j) * PART_U for sp in range_constexpr(S)]
            mls = [Vec(buffer_ops.buffer_load(pr, ((u + NDT) * 64 + lane) * 4, vec_width=2, dtype=fx.Int32,
                                              cache_modifier=PART_SCOPE)) for u in us]
            bigs = [_as_f32(x[0]) for x in mls]
            top = bigs[0]
            for sp in range_constexpr(1, S):
                top = _maxf_nn(top, bigs[sp])
            top = (top == neg_inf).select(fx.Float32(0.0), top)
            ws = [fx.Float32(_exp2(b_ - top)) for b_ in bigs]
            l_all = fx.Float32(0.0)
            for sp in range_constexpr(S):
                l_all = l_all + _as_f32(mls[sp][1]) * ws[sp]
            inv_all = (l_all > fx.Float32(0.0)).select(fx.Float32(1.0) / l_all, fx.Float32(0.0))
            acc_all = [zero4 for _ in range_constexpr(NDT)]
            for sp in range_constexpr(S):
                wv = Vec.filled(4, ws[sp], fx.Float32)
                for dt in range_constexpr(NDT):
                    part = Vec(buffer_ops.buffer_load(pr, ((us[sp] + dt) * 64 + lane) * 4, vec_width=4,
                                                      dtype=fx.Int32, cache_modifier=PART_SCOPE)).bitcast(fx.Float32)
                    acc_all[dt] = acc_all[dt] + part * wv
            store_out(j, acc_all, inv_all)

        for r0 in range_constexpr(0, CG, MR):
            if const_expr(r0 > 0):
                fx.gpu.barrier()  # the previous round's reads are done
            put_round(r0)
            fx.gpu.barrier()
            for j in range_constexpr(r0, min(CG, r0 + MR)):
                if w == j % NW:
                    acc, big_raw, l_tot = merge_tile(j, r0)
                    if const_expr(S > 1):
                        u0 = ((tid * S + split) * CG + j) * PART_U
                        for dt in range_constexpr(NDT):
                            buffer_ops.buffer_store(acc[dt].bitcast(fx.Int32), pr, ((u0 + dt) * 64 + lane) * 4,
                                                    cache_modifier=PART_SCOPE)
                        buffer_ops.buffer_store(
                            Vec.from_elements([_bits(big_raw), _bits(l_tot), fx.Int32(0), fx.Int32(0)], fx.Int32),
                            pr, ((u0 + NDT) * 64 + lane) * 4, cache_modifier=PART_SCOPE)
                    else:
                        inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
                        store_out(j, acc, inv)
        if const_expr(S > 1):
            # every partial of this workgroup is stored before its ticket; the last of the S combines
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if tx == 0:
                smem.ticket.ptr[0] = _global_atomic_add(cnt_addr, 1)
            fx.gpu.barrier()
            last = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(smem.ticket.ptr[0])))
            if last == S - 1:
                for j in range_constexpr(CG):
                    if w == j % NW:
                        combine_store(j)
            if (last == S - 1) & (tx == 0):
                _global_i32_ptr(cnt_addr)[0] = fx.Int32(0)
        if const_expr(TS):
            stamp()
            tsr = buffer_ops.create_buffer_resource_from_addr(fx.Int64(TS), num_records_bytes=fx.Int32(1 << 26))
            for k in range_constexpr(len(stamps)):
                buffer_ops.buffer_store(stamps[k], tsr, (bx * NW + w) * 16 + k, mask=lane == 0)

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_qsl: fx.Int64,
        arg_out: fx.Int64,
        arg_part: fx.Int64,
        arg_cnt: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_reqs: fx.Int32,
        i32_rows: fx.Int32,
        i32_H: fx.Int32,
        i32_hkv: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_head_b: fx.Int32,
        f32_c: fx.Float32,
        i32_q_s: fx.Int32,
        i32_grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(i32_reqs, i32_bt_s, i32_page_b, i32_head_b, i32_H, i32_hkv, arg_seq, arg_qsl, arg_bt, arg_q,
               arg_cache, arg_out, arg_part, arg_cnt, i64_part_bytes, i32_rows, f32_c, i32_q_s).launch(
            grid=(i32_grid_x, i32_hkv, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1 if CG >= 3 else 2}
    return launch
