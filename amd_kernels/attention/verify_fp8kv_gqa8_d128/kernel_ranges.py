# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Speculative-verify attention of full-attention layers over fp8 K/V pages (gfx950, FlyDSL).

Every request has ``ql`` query positions at the end of its sequence (causal inside the block) and 8 query heads
per KV head, so its ``8 ql`` query rows share one KV stream. K / V are e4m3 (one per-tensor scale each), stored
per token as 128 K bytes then 128 V bytes; they are widened to bf16 (exact), bf16 Q, fp32 scores, online softmax
in fp32 (exp2), P rounded to bf16, fp32 accumulation. The K scale folds into the score scale, the V scale into
the combine.

Query columns: an MFMA tile is 16 columns = 2 positions x 8 heads (column n: position 2 j + n // 8 of tile j,
head n % 8), ``ceil(ql / 2)`` tiles per request; a wave keeps every tile's O^T (fp32) and Q^T in registers. The S^T
operand layout and the permuted head dims of QK are those of ``swa_decode_fp8kv_gqa16_d128/kernel.py`` with a tile in
place of a row, so S^T's lanes are P^T's operand.

Data path: each wave streams its chunks (32 tokens = 8 KB) into its own ``stages`` LDS slots by ``buffer_load ... lds``
(``stages - 1`` chunks in flight, explicit vmcnt waits, past a sequence end the bytes read as zero); 16-byte columns
are XOR-swizzled by key so the K row reads (``ds_read_b128``) and the V^T reads are bank-conflict free. V^T comes
transposed out of LDS by ``ds_read_b64_tr_b8`` (lane l of a 16-lane group supplies an 8-byte row, lane i receives
byte i % 8 of the rows of lanes 2 j + i // 8). Softmax keeps P against the running max as it is and only takes a
chunk's max (rescaling O) when some lane's P sum passes 2^8 (or on the first chunk).

Work: the requests' 32-key chunks, concatenated, are cut into ``G`` equal ranges (one per workgroup, computed on
device from ``seq_lens``), so a workgroup's time tracks the total KV bytes, not the longest request. A range
holds segments of one or more requests; inside a segment chunk c goes to wave c mod 4. A segment's 4 waves merge
through LDS and leave the segment's normalized O and log2-sum-exp per column in partial slot ``wg + request``;
``combine`` merges a request's slots in workgroup order (deterministic).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from . import CH, MAX_QL, MAX_REQS
from .kernel import _request_group

D = 128
HG = 8  # query heads per KV head
NC = 16  # MFMA columns per tile: 2 positions x 8 heads
TOK_B = 2 * D
NDT = D // 16
NKS = D // 32
NW = 4
LOG2E = 1.4426950409
PRELOAD_HINTS = {
    "llvm_options": {
        "amdgpu-kernarg-preload": True,
        "amdgpu-kernarg-preload-count": 16,
    }
}


def tiles(ql: int) -> int:
    return (ql + 1) // 2


def part_floats(ql: int) -> int:
    """fp32 per partial slot: O (tiles x NDT x 64 lanes x 4) then the log2-sum-exp (tiles x 16)."""
    return tiles(ql) * (NDT * 64 * 4 + NC)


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


def _nnan():
    return _ir.Attribute.parse("#arith.fastmath<nnan>")


def _maxf_nn(a, b):
    return fx.Float32(_arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=_nnan()).result)


def _xlane4(x, op):
    """``op`` over lanes L, L^16, L^32, L^48, broadcast to all four."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = op(_as_f32(a), _as_f32(b))
    a, b = _permlane_swap(_rocdl.permlane16_swap, _bits(m), _bits(m))
    return op(_as_f32(a), _as_f32(b))


def _pk_bf16(a, b):
    """Two fp32 -> one dword of two bf16 (RNE), ``a`` low (a native fptrunc: LLVM sees its hazards)."""
    return fx.Int32(Vec.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0])


def _mfma(a4, b4, acc):
    """v_mfma_f32_16x16x32_bf16: lane (i, q) gives A[i][8q:8q+8], B[8q:8q+8][i], gets D[4q + e][i]."""
    a = Vec(a4).bitcast(fx.BFloat16)
    b = Vec(b4).bitcast(fx.BFloat16)
    return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [a, b, acc, 0, 0, 0]))


def _exp2(x):
    return fx.Float32(fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(x).ir_value()))


def _bf16x2_e4m3(word, hi):
    return Vec(
        fx.rocdl.cvt_scalef32_pk_bf16_fp8(
            Vec.make_type(2, fx.BFloat16), fx.as_ir_value(fx.Int32(word)), fx.as_ir_value(fx.Float32(1.0)), hi
        )
    ).bitcast(fx.Int32)[0]


def _bf16x8_e4m3(lo, hi):
    return Vec.from_elements(
        [_bf16x2_e4m3(lo, False), _bf16x2_e4m3(lo, True), _bf16x2_e4m3(hi, False), _bf16x2_e4m3(hi, True)], fx.Int32
    )


def _popcount_ballot(pred):
    bits = fx.rocdl.ballot(T.i64, pred)
    return fx.Int32(_llvm.call_intrinsic(T.i64, "llvm.ctpop.i64", [fx.as_ir_value(fx.Int64(bits))], [], []))


def _work_map(arg_seq, i32_reqs, lane, ql):
    """Per lane l (request l): its sequence length, chunk count and the exclusive prefix of the counts."""
    seq_p = _global_i32_ptr(arg_seq)
    ok = lane < i32_reqs
    s = fx.Int32(seq_p[ok.select(lane, fx.Int32(0))])
    s = ok.select(s, fx.Int32(0))
    nch = (s >= ql).select((s + (CH - 1)) // CH, fx.Int32(0))
    scan = nch
    for sh in (1, 2, 4, 8, 16, 32):
        src = (lane >= sh).select((lane - sh) * 4, fx.Int32(0))
        got = fx.Int32(fx.rocdl.ds_bpermute(T.i32, fx.as_ir_value(src), fx.as_ir_value(scan)))
        scan = scan + (lane >= sh).select(got, fx.Int32(0))
    return s, nch, scan - nch, fx.Int32(fx.rocdl.readlane(T.i32, scan, 63))


_AA = {}


def _alias_scopes():
    """(DMA scope, read scope): LDS DMA stores and LDS loads never alias for LLVM's waitcnt insertion (the kernel
    orders them with explicit vmcnt waits) (fp8_dense_mla_decode_h96_kv512/kernel.py)."""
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


def _lds_llvm_ptr(addr):
    return fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(fx.Int32(addr))))


def _lds_read(n, addr):
    w_, r_ = _alias_scopes()
    return Vec(
        _llvm.LoadOp(T.vec(n, T.i32), _lds_llvm_ptr(addr), alignment=4 * n, alias_scopes=r_, noalias_scopes=w_).result
    )


def _lds_tr8(addr):
    w_, r_ = _alias_scopes()
    return Vec(_rocdl.ds_read_tr8_b64_(T.vec(2, T.i32), _lds_llvm_ptr(addr), alias_scopes=r_, noalias_scopes=w_))


def _dma16(rsrc, lds_addr, voff):
    """``buffer_load ... lds``: 16 bytes per lane into LDS at ``lds_addr + lane * 16``."""
    w_, r_ = _alias_scopes()
    lds = _llvm.IntToPtrOp(_ir.Type.parse("!llvm.ptr<3>"), fx.as_ir_value(fx.Int32(lds_addr)))
    fx.rocdl.raw_ptr_buffer_load_lds(
        rsrc, lds.result, fx.Int32(16), fx.Int32(voff), fx.Int32(0), fx.Int32(0), aux=0, alias_scopes=w_,
        noalias_scopes=r_,
    )


def _swz(key):
    """16-byte column swizzle of a staged key row: conflict-free K rows (16 keys 8 a + 4 st + b) and V rows (8 keys
    8 g + j) for the reads below."""
    return (key & 3) | ((((key >> 2) ^ (key >> 3)) & 1) << 2) | (((key >> 4) & 1) << 3)


def compile_verify(ql: int, block_size: int, stages: int = 4, stale: bool = True, grouped: bool = False):
    """``ql``: query positions per request (1..10). ``block_size``: tokens per page (a multiple of 32).
    ``stages``: chunks per wave in LDS (``stages - 1`` in flight while one is computed)."""
    assert 1 <= ql <= MAX_QL and block_size % CH == 0 and stages >= 2
    QL, BS, NSTG = ql, block_size, stages
    NT = tiles(QL)
    PF = part_floats(QL)
    LSE0 = NT * NDT * 64 * 4
    STALE = stale
    STALE_BITS = 8
    QSZ = NT * NKS * 64 * 4
    STG_B = CH * TOK_B  # one staged chunk
    name = f"verify_fp8kv_bf16mfma_gqa8_d128_q{QL}_p{BS}_s{NSTG}" + ("_st" if stale else "")
    if grouped:
        name += "_grouped"
    assert NW * NDT * 64 * 16 + NW * 2 * 64 * 4 <= NW * NSTG * STG_B

    @fx.struct
    class Shared:
        stg: fx.Array[fx.Int32, NW * NSTG * STG_B // 4, 16]
        q: fx.Array[fx.Int32, QSZ, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,  # workgroups
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_q_s: fx.Int32,  # q row stride (elements)
        i32_hkv: fx.Int32,
        i32_head_b: fx.Int32,
        f32_c: fx.Float32,  # sm_scale * log2(e)
        arg_seq: fx.Int64,
        arg_bt: fx.Int64,
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_ks: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx = fx.thread_idx.x
        if const_expr(grouped):
            first, i32_reqs, arg_seq, arg_part = _request_group(i32_reqs, arg_seq, arg_part, i64_part_bytes)
            arg_q = arg_q + fx.Int64(first) * QL * fx.Int64(i32_q_s) * 2
            arg_bt = arg_bt + fx.Int64(first) * fx.Int64(i32_bt_s) * 4
        wg = fx.block_idx.x
        kvh = fx.block_idx.y
        lane = tx % 64
        w = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        n, g = lane % 16, lane // 16
        f32p = fx.PointerType.get(T.f32, address_space=fx.AddressSpace.Global, alignment=4)
        c = f32_c * fx.Float32(fx.inttoptr(f32p, fx.Int64(arg_ks))[0])
        neg_inf = fx.Float32(float("-inf"))
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        bt = _global_i32_ptr(arg_bt)
        stg0 = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(fx.ptrtoint(smem.stg.ptr))))
        wstg = stg0 + w * (NSTG * STG_B)

        s_lane, nch_lane, cum_lane, total = _work_map(arg_seq, i32_reqs, lane, QL)
        lo = (wg * total) // i32_g
        hi = ((wg + 1) * total) // i32_g
        end_lane = cum_lane + nch_lane
        live = lane < i32_reqs
        i0 = fx.Int32(fx.rocdl.readfirstlane(T.i32, _popcount_ballot(live & (end_lane <= lo))))
        i1 = fx.Int32(fx.rocdl.readfirstlane(T.i32, _popcount_ballot(live & (cum_lane < hi))))

        lds_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        q_lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, smem.q.ptr), fx.make_layout(QSZ, 1)), fx.make_layout(4, 1)
        )
        o_lds = fx.logical_divide(
            fx.make_view(fx.recast_iter(fx.Int32, smem.stg.ptr), fx.make_layout(NW * NDT * 64 * 4, 1)),
            fx.make_layout(4, 1),
        )
        ml_base = NW * NDT * 64 * 4  # dwords into stg
        ml = smem.stg.ptr
        qr = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=fx.Int64(i32_reqs * QL) * fx.Int64(i32_q_s) * 2
        )
        pr = buffer_ops.create_buffer_resource_from_addr(arg_part, num_records_bytes=i64_part_bytes)
        t_col = [fx.Int32(min(2 * j, QL - 1)) + (n // 8) for j in range_constexpr(NT)]
        t_col = [(t > QL - 1).select(fx.Int32(QL - 1), t) for t in t_col]
        # DMA: instruction i, lane l -> staged slot (key 4 i + l // 16, column l % 16) <- global column ^ swizzle
        dma_voff = []
        for i in range_constexpr(STG_B // 1024):
            key = 4 * i + lane // 16
            dma_voff.append(key * TOK_B + ((lane % 16) ^ _swz(key)) * 16)
        # K rows of the S^T tiles (st): key 8 (n // 4) + 4 st + n % 4, 16 B at dims 64 h + 16 g
        k_off = []
        for st in range_constexpr(2):
            kr = 8 * (n // 4) + 4 * st + n % 4
            k_off.append([kr * TOK_B + (((4 * h) + g) ^ _swz(kr)) * 16 for h in range_constexpr(2)])
        # V^T d-tile dt via ds_read_b64_tr_b8: lane l of group g supplies key 8 g + l // 2, V dims 16 dt + 8 (l % 2)
        vkey = 8 * g + n // 2
        v_off = [vkey * TOK_B + (((NDT + dt) ^ _swz(vkey)) * 16) + 8 * (n % 2) for dt in range_constexpr(NDT)]

        for seg in range(fx.Index(i0), fx.Index(i1), fx.Index(1)):
            req = fx.Int32(seg)
            seq_len = fx.Int32(fx.rocdl.readlane(T.i32, s_lane, req))
            cum = fx.Int32(fx.rocdl.readlane(T.i32, cum_lane, req))
            nch = fx.Int32(fx.rocdl.readlane(T.i32, nch_lane, req))
            a = (lo > cum).select(lo, cum) - cum
            e_ = cum + nch
            b = (hi < e_).select(hi, e_) - cum
            ctx = seq_len - QL
            n_my = (b - a > w).select((b - a - w + (NW - 1)) // NW, fx.Int32(0))
            n_my = fx.Int32(fx.rocdl.readfirstlane(T.i32, n_my))
            if b > a:
                bt_row = req * i32_bt_s

                def pages(blk64):
                    """Lane l: the page of this wave's chunk 64 blk64 + l (page 0 past the wave's chunks)."""
                    it_l = blk64 * 64 + lane
                    ok = it_l < n_my
                    idx = ((a + w + it_l * NW) * CH) // BS
                    pgv = fx.Int32(bt[bt_row + ok.select(idx, fx.Int32(0))])
                    return ok.select(pgv, fx.Int32(0))

                def dma_chunk(it, pv):
                    """Chunk ``it`` of this wave into its stage ``it % NSTG`` (past the wave's chunks: no bytes)."""
                    ok = it < n_my
                    itc = ok.select(it, fx.Int32(0))
                    cc = a + w + itc * NW
                    pg = fx.Int32(fx.rocdl.readlane(T.i32, pv, it % 64))
                    tok0 = (cc * CH) % BS
                    valid = seq_len - cc * CH
                    valid = (valid > CH).select(fx.Int32(CH), valid)
                    valid = ok.select(valid, fx.Int32(0))
                    valid = fx.Int32(fx.rocdl.readfirstlane(T.i32, valid))
                    rs = buffer_ops.create_buffer_resource_from_addr(
                        arg_cache + fx.Int64(pg) * fx.Int64(i32_page_b) + fx.Int64(kvh * i32_head_b + tok0 * TOK_B),
                        num_records_bytes=valid * TOK_B,
                    )
                    sb = wstg + (it % NSTG) * STG_B
                    for i in range_constexpr(STG_B // 1024):
                        _dma16(rs, sb + i * 1024, dma_voff[i])

                # Q^T into LDS: tile j, k-step ks = 2 h + s, lane (n, g): dims 64 h + 16 g + 8 s .. + 8 of column n
                fx.gpu.barrier()  # the previous segment's LDS reads are done
                NQI = (NT * NC * 16 + 64 * NW - 1) // (64 * NW)
                q_items = []
                for k in range_constexpr(NQI):
                    item = tx + k * (64 * NW)
                    j_i = item // (NC * 16)
                    col = (item // 16) % NC
                    p = item % 16
                    t_i = 2 * j_i + col // 8
                    t_i = (t_i > QL - 1).select(fx.Int32(QL - 1), t_i)
                    row = req * QL + t_i
                    qv = fx.Vector(
                        buffer_ops.buffer_load(
                            qr, (row * i32_q_s + (kvh * HG + col % 8) * D + 8 * p) // 2, vec_width=4, dtype=fx.Int32
                        )
                    )
                    q_items.append((item, j_i, col, p, qv))
                pv0 = pages(fx.Int32(0))
                pv1 = pages(fx.Int32(1))
                for k in range_constexpr(NQI):
                    item, j_i, col, p, qv = q_items[k]
                    ks_i = 2 * (p // 8) + p % 2
                    g_i = (p % 8) // 2
                    if item < NT * NC * 16:
                        r_q = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        r_q.store(qv)
                        fx.copy(lds_atom, r_q, fx.slice(q_lds, (None, (j_i * NKS + ks_i) * 64 + g_i * 16 + col)))
                for dd in range_constexpr(NSTG - 1):
                    dma_chunk(fx.Int32(dd), pv0)
                fx.gpu.barrier()

                khi = [ctx + t_col[j] + 1 for j in range_constexpr(NT)]
                full_hi = ctx + 1

                def q_frag(j, ks):
                    r_f = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                    fx.copy(lds_atom, fx.slice(q_lds, (None, (j * NKS + ks) * 64 + lane)), r_f)
                    return Vec(r_f.load())

                q_regs = [[q_frag(j, ks) for ks in range_constexpr(NKS)] for j in range_constexpr(NT)]

                def qk(sb):
                    """S^T of every tile: value 4 st + e of tile j is key 8 g + 4 st + e of the chunk."""
                    kraw = []
                    for st in range_constexpr(2):
                        for h in range_constexpr(2):
                            kd = _lds_read(4, sb + k_off[st][h])
                            kraw += [kd[i] for i in range_constexpr(4)]
                    s_all = [[zero4, zero4] for _ in range_constexpr(NT)]
                    for ks in range_constexpr(NKS):
                        kf = [
                            _bf16x8_e4m3(
                                kraw[st * 8 + (ks // 2) * 4 + 2 * (ks % 2)], kraw[st * 8 + (ks // 2) * 4 + 2 * (ks % 2) + 1]
                            )
                            for st in range_constexpr(2)
                        ]
                        for j in range_constexpr(NT):
                            s_all[j] = [_mfma(kf[st], q_regs[j][ks], s_all[j][st]) for st in range_constexpr(2)]
                    return [[s_all[j][i // 4][i % 4] for i in range_constexpr(8)] for j in range_constexpr(NT)]

                def v_frags(sb):
                    """V^T operands: d-tile dt, lane (n, g): dim 16 dt + n of keys 8 g .. 8 g + 7 (bf16 pairs)."""
                    vf = []
                    for dt in range_constexpr(NDT):
                        r = _lds_tr8(sb + v_off[dt])
                        vf.append(_bf16x8_e4m3(r[0], r[1]))
                    return vf

                def exps(a_all, m_ref):
                    pfs = []
                    psum = []
                    for j in range_constexpr(NT):
                        p = [_exp2(fx.math.fma(x, c, -m_ref[j])) for x in a_all[j]]
                        ps = p[0]
                        for i in range_constexpr(1, 8):
                            ps = ps + p[i]
                        psum.append(ps)
                        pfs.append(Vec.from_elements([_pk_bf16(p[2 * i], p[2 * i + 1]) for i in range_constexpr(4)], fx.Int32))
                    return pfs, psum

                def attend(sb, k0, m_t, l_t, o_t):
                    a_all = qk(sb)
                    edge = k0 + CH > full_hi
                    if edge:
                        key = k0 + 8 * g
                        a_all = [
                            [(key + i < khi[j]).select(a_all[j][i], neg_inf) for i in range_constexpr(8)]
                            for j in range_constexpr(NT)
                        ]
                    if const_expr(STALE):
                        # P against the running max as it is; a chunk that lifts some lane's P sum past
                        # 2^STALE_BITS (or the first one) takes the max and rescales O
                        pfs, psum = exps(a_all, m_t)
                        hot = (psum[0] > fx.Float32(2.0 ** STALE_BITS)) | (m_t[0] == neg_inf)
                        for j in range_constexpr(1, NT):
                            hot = hot | (psum[j] > fx.Float32(2.0 ** STALE_BITS)) | (m_t[j] == neg_inf)
                        m_n = m_t
                        if fx.Int64(fx.rocdl.ballot(T.i64, hot)) != fx.Int64(0):
                            m_n = []
                            for j in range_constexpr(NT):
                                mx = a_all[j][0]
                                for i in range_constexpr(1, 8):
                                    mx = _maxf_nn(mx, a_all[j][i])
                                m_n.append(_maxf_nn(m_t[j], _xlane4(mx, _maxf_nn) * c))
                            m_use = [(m_n[j] == neg_inf).select(fx.Float32(0.0), m_n[j]) for j in range_constexpr(NT)]
                            alphas = [_exp2(m_t[j] - m_use[j]) for j in range_constexpr(NT)]
                            o_t = [
                                [o_t[j][dt] * Vec.filled(4, alphas[j], fx.Float32) for dt in range_constexpr(NDT)]
                                for j in range_constexpr(NT)
                            ]
                            l_t = [l_t[j] * alphas[j] for j in range_constexpr(NT)]
                            m_n = m_use
                            pfs, psum = exps(a_all, m_use)
                    else:
                        m_n = []
                        for j in range_constexpr(NT):
                            mx = a_all[j][0]
                            for i in range_constexpr(1, 8):
                                mx = _maxf_nn(mx, a_all[j][i])
                            m_n.append(_maxf_nn(m_t[j], _xlane4(mx, _maxf_nn) * c))
                        grew = m_n[0] > m_t[0]
                        for j in range_constexpr(1, NT):
                            grew = grew | (m_n[j] > m_t[j])
                        m_use = [(m_n[j] == neg_inf).select(fx.Float32(0.0), m_n[j]) for j in range_constexpr(NT)]
                        if fx.Int64(fx.rocdl.ballot(T.i64, grew)) != fx.Int64(0):
                            alphas = [_exp2(m_t[j] - m_use[j]) for j in range_constexpr(NT)]
                            o_t = [
                                [o_t[j][dt] * Vec.filled(4, alphas[j], fx.Float32) for dt in range_constexpr(NDT)]
                                for j in range_constexpr(NT)
                            ]
                            l_t = [l_t[j] * alphas[j] for j in range_constexpr(NT)]
                        pfs, psum = exps(a_all, m_use)
                    l_o = [l_t[j] + psum[j] for j in range_constexpr(NT)]
                    vf = v_frags(sb)
                    o_o = [[_mfma(vf[dt], pfs[j], o_t[j][dt]) for dt in range_constexpr(NDT)] for j in range_constexpr(NT)]
                    return m_n, l_o, o_o

                init = [neg_inf for _ in range_constexpr(NT)]
                init += [fx.Float32(0.0) for _ in range_constexpr(NT)]
                init += [zero4 for _ in range_constexpr(NT * NDT)]
                init += [pv0, pv1]
                n_st = 2 * NT + NT * NDT
                results = init
                for it, st_ in range(fx.Index(0), fx.Index(n_my), fx.Index(1), init=[fx.as_ir_value(x) for x in init]):
                    m_t = [fx.Float32(st_[j]) for j in range_constexpr(NT)]
                    l_t = [fx.Float32(st_[NT + j]) for j in range_constexpr(NT)]
                    o_t = [[Vec(st_[2 * NT + j * NDT + dt]) for dt in range_constexpr(NDT)] for j in range_constexpr(NT)]
                    pv_c = fx.Int32(st_[n_st])
                    pv_n = fx.Int32(st_[n_st + 1])
                    it32 = fx.Int32(it)
                    x = it32 + (NSTG - 1)
                    if x % 64 == 0:
                        pv_c = pv_n
                        pv_n = pages(x // 64 + 1)
                    dma_chunk(x, pv_c)
                    # chunk it has landed once only the NSTG - 1 younger chunks' DMAs may be outstanding
                    fx.rocdl.s_waitcnt(vmcnt=(NSTG - 1) * (STG_B // 1024))
                    fx.rocdl.sched_barrier(0)
                    k0 = (a + w + it32 * NW) * CH
                    m_t, l_t, o_t = attend(wstg + (it32 % NSTG) * STG_B, k0, m_t, l_t, o_t)
                    state = m_t + l_t + [o for row in o_t for o in row] + [pv_c, pv_n]
                    results = yield [fx.as_ir_value(x_) for x_ in state]

                # merge the waves through LDS (the stages), tile by tile; wave w merges d-tiles 2 w, 2 w + 1
                fx.rocdl.s_waitcnt(vmcnt=0)
                slot = (wg + req) * i32_hkv + kvh
                pbase = slot * PF
                for j in range_constexpr(NT):
                    fx.gpu.barrier()
                    ml[ml_base + (w * 2) * 64 + lane] = _bits(fx.Float32(results[j]))
                    ml[ml_base + (w * 2 + 1) * 64 + lane] = _bits(fx.Float32(results[NT + j]))
                    for dt in range_constexpr(NDT):
                        r_w = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                        r_w.store(Vec(results[2 * NT + j * NDT + dt]).bitcast(fx.Int32))
                        fx.copy(lds_atom, r_w, fx.slice(o_lds, (None, (w * NDT + dt) * 64 + lane)))
                    fx.gpu.barrier()
                    ms = [_as_f32(ml[ml_base + (ww * 2) * 64 + lane]) for ww in range_constexpr(NW)]
                    big = ms[0]
                    for ww in range_constexpr(1, NW):
                        big = _maxf_nn(big, ms[ww])
                    big_raw = big
                    big = (big == neg_inf).select(fx.Float32(0.0), big)
                    wt = [fx.Float32(_exp2(ms[ww] - big)) for ww in range_constexpr(NW)]
                    l_tot = fx.Float32(0.0)
                    for ww in range_constexpr(NW):
                        l_tot = l_tot + _as_f32(ml[ml_base + (ww * 2 + 1) * 64 + lane]) * wt[ww]
                    l_tot = _xlane4(l_tot, lambda x_, y_: x_ + y_)
                    inv = (l_tot > fx.Float32(0.0)).select(fx.Float32(1.0) / l_tot, fx.Float32(0.0))
                    for h2 in range_constexpr(2):
                        dt = 2 * w + h2
                        acc = zero4
                        for ww in range_constexpr(NW):
                            r_c = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
                            fx.copy(lds_atom, fx.slice(o_lds, (None, (ww * NDT + dt) * 64 + lane)), r_c)
                            acc = acc + Vec(r_c.load()).bitcast(fx.Float32) * Vec.filled(4, wt[ww], fx.Float32)
                        acc = acc * Vec.filled(4, inv, fx.Float32)
                        buffer_ops.buffer_store(acc.bitcast(fx.Int32), pr, pbase + ((j * NDT + dt) * 64 + lane) * 4)
                    lse = (l_tot > fx.Float32(0.0)).select(big_raw + fx.math.log2(l_tot), neg_inf)
                    buffer_ops.buffer_store(_bits(lse), pr, pbase + LSE0 + j * NC + n, mask=(w == 0) & (g == 0))
            else:
                # an empty range inside a request (fewer chunks than workgroups): an empty partial
                for j in range_constexpr(NT):
                    buffer_ops.buffer_store(
                        _bits(neg_inf), pr, ((wg + req) * i32_hkv + kvh) * PF + LSE0 + j * NC + n, mask=(w == 0) & (g == 0)
                    )

    @flyc.jit
    def launch(
        arg_q: fx.Int64,
        arg_cache: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_ks: fx.Int64,
        arg_part: fx.Int64,
        i64_part_bytes: fx.Int64,
        i32_reqs: fx.Int32,
        i32_g: fx.Int32,
        i32_q_s: fx.Int32,
        i32_hkv: fx.Int32,
        i32_bt_s: fx.Int32,
        i32_page_b: fx.Int32,
        i32_head_b: fx.Int32,
        f32_c: fx.Float32,
        stream: fx.Stream,
    ):
        groups = (i32_reqs + MAX_REQS - 1) // MAX_REQS if const_expr(grouped) else 1
        kernel(
            i32_reqs, i32_g, i32_bt_s, i32_page_b, i32_q_s, i32_hkv, i32_head_b, f32_c, arg_seq, arg_bt, arg_q,
            arg_cache, arg_ks, arg_part, i64_part_bytes,
        ).launch(grid=(i32_g, i32_hkv, groups), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = {**PRELOAD_HINTS, "waves_per_eu": 1}
    return launch
