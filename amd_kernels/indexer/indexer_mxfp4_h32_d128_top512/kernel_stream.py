# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The top-512 of decode rows by streaming: one workgroup a row (256 threads; 512 for a shorter chain at few rows)
holds no row-wide data in registers, so three or four rows share a CU, every row of a step up to 768 rows is one round
and a row of any length up to ``blocks`` 8-token blocks takes the same launch.

Block modes start from the walk's block maxima (``kernel_scores``):

1. Threshold (rows of more than ``cap`` blocks): a weighted sample of the row's maxima (its first 128 and last 512
   blocks exactly, jittered strata of 4 blocks in between) gives three keys above which about ``tmid``, ``ta`` (more)
   and ``tc`` (fewer) of the row's blocks lie: one 11-bit histogram round over the sample's range and one over the
   bins between ``ta``'s and ``tc``'s.
2. Stream: one read of the maxima keeps every block whose key is at least the ``tmid`` threshold in an LDS list of
   (key, id) pairs, ascending in id by construction (a chunk's waves own consecutive slices, the counts are exchanged
   once a chunk), and counts the blocks at least ``ta``'s / ``tc``'s threshold and the valid ones. A list outside
   [k, cap] streams again at the counted threshold that fits (or takes every valid block when they fit); if none fits,
   an exact three-pass radix over the row finds the k-th key and a last stream keeps exactly the k best: slow, for
   tied or adversarial rows only.
3. The 512 best blocks of the list by (key descending, id ascending): 11-bit histogram rounds over the list's range,
   the last bin's few keys ranked by comparison, an ordered compaction. The candidate source layer also takes the 2047
   best others (the newest key's block stays out of the stream and is appended last, it has the highest id) and writes
   them with the newest block as the candidate list.
4. The 512 blocks' tokens are scored again with the walk's arithmetic (``token_logit``: the same bits), their pages and
   attention slot pages prefetched to LDS first, and the 512 best tokens are selected the same way among the tokens
   whose key is at least the 512th block's (the 512 blocks' best tokens are 512 tokens at or above it).

``gathered`` mode selects from the candidate consumer's token logits (``kernel_cand_logits``: the 2048 candidate
blocks' 16384 tokens a row) with steps 1-3 and writes position ``8 * ids[e // 8] + e % 8`` of entry ``e``.

Keys are the order-preserving signed ints of the fp32 values (``common.key_of`` ^ 0x80000000: -0 below +0, NaN and
-inf invalid), ties go to the lower position, positions ascending, -1 padded: the same total order and the same bits
as the block select (``kernel_select``) and the token select (``kernel_tokens``).
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .common import BLOCK, CANDIDATES, F, H, I, I64, NEG_INF, TOPK, gptr, mfma_fp4, token_logit, wave_scan_incl, xor_lane

INT_MIN = -2147483648
NT = 256  # threads a row
NW = NT // 64
NBITS = 11  # histogram rounds
NBIN = 1 << NBITS
G = NBIN // 64  # bins one lane sums in a bin scan
HSZ = NBIN + 64  # bins, then one dummy word a lane
POPMAX = 64  # keys of the last bin ranked by comparison
HQ, TQ = 32, 128  # sample: head / tail quads (4 blocks) taken exactly
SQ = 2  # sample quads a thread
V = 4  # stream: float4 loads a thread a chunk (4096 blocks a chunk)
CH = NT * 4 * V
SW = V * 256  # blocks of a wave's slice of a chunk
# mode: (k, list capacity, tmid, ta, tc)
MODES = {
    "dense": (TOPK, 2048, 1024, 1700, 680),
    "source": (CANDIDATES - 1, 4096, 2900, 3600, 2350),
    "gathered": (TOPK, 2048, 1024, 1700, 680),
}


def _uniform(v):
    return I(rocdl.readfirstlane(T.i32, I(v)))


def _readlane(v, ln):
    return I(rocdl.readlane(T.i32, I(v), I(ln)))


def _ballot(pred):
    return I64(rocdl.ballot(T.i64, pred))


def _popc(mask):
    return I(fx.math.ctpop(mask).to(I))


def _lane_prefix(mask):
    lo = mask.to(I)
    hi = (mask >> I64(32)).to(I)
    m0 = I(rocdl.mbcnt_lo(T.i32, fx.as_ir_value(lo), fx.as_ir_value(I(0))))
    return I(rocdl.mbcnt_hi(T.i32, fx.as_ir_value(hi), fx.as_ir_value(m0)))


def _lsr(x, s):
    """Logical shift right of an i32 (``s`` an int or an i32 in 0..31)."""
    if isinstance(s, int):
        return x if s == 0 else (x >> s) & ((1 << (32 - s)) - 1)
    return (s == 0).select(x, (x >> s) & ((I(1) << (I(32) - s)) - 1))


def _bitlen(x):
    return I(32) - I(fx.math.ctlz(x).to(I))


def _skey(x):
    """Order-preserving signed key of an fp32; INT_MIN for NaN and -inf."""
    b = x.bitcast(I)
    k = (b < I(0)).select(b ^ I(0x7FFFFFFF), b)
    return ((x == x) & (x > F(NEG_INF))).select(k, I(INT_MIN))


def _sts(field, idx, v):
    """LDS store (a call, so a dynamic if / for does not take the shared struct for a branch result)."""
    field.ptr[idx] = v


def _lds_ptr(addr, align):
    return fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Shared, align), I(addr))


def _lds_load(n, addr, align):
    return Vec(fx.ptr_load(_lds_ptr(addr, align), result_type=T.vec(n, T.i32)))


def _lds_store(vals, addr, align):
    fx.ptr_store(Vec.from_elements([I(v) for v in vals], I).ir_value(), _lds_ptr(addr, align))


@functools.cache
@launcher
def compile_stream_select(
    next_n: int,
    page_entries: int,
    blocks: int,
    mode: str = "dense",
    slot_log2: int = 0,
    slot_rows: int = 1024,
    nt: int = NT,
):
    """``blocks``: the most 8-token blocks of a row (the workspace's tier; a longer row is truncated); ``mode``
    ``dense`` (the 512 best keys), ``source`` (also the 2048 candidate blocks) or ``gathered`` (the candidate consumer's
    token logits); ``slot_log2`` (> 0): also the sparse attention's ragged slot lists for up to ``slot_rows`` rows (a
    multiple of ``nt``); ``nt``: threads a row (256 or 512)."""
    P, NN, NB = page_entries, next_n, blocks
    NT, NW = nt, nt // 64  # threads a row (256: up to four rows a CU; 512: a shorter chain, two a CU)
    CH = NT * 4 * V
    assert NT in (256, 512)
    SOURCE = mode == "source"
    GATHERED = mode == "gathered"
    K, CAP, TMID, TA, TC = MODES[mode]
    CAPL = CAP - 1 if SOURCE else CAP  # the list's entries a stream may keep (the source appends the newest block)
    LSZ = CAP + 64
    NTOK = TOPK * BLOCK
    LST = max(2 * LSZ, NTOK + 64)  # (key, id) pairs; later the token logits
    PER = CAP // NT
    PERT = NTOK // NT
    TPW = NTOK // 32 // NW  # rescoring tiles of a wave
    FL = 8  # rescoring tiles whose loads are in flight together
    LOGP = P.bit_length() - 1
    MAX_ROWS = slot_rows
    assert mode in MODES and P in (64, 128) and TPW % FL == 0 and MAX_ROWS % NT == 0 and PERT * NW <= 64
    name = (
        f"indexer_mxfp4_stream_select_h32_d128_top512_nn{NN}_p{P}_nb{NB}_{mode}"
        + (f"_slots{slot_log2}_r{slot_rows}" if slot_log2 else "")
        + (f"_t{NT}" if NT != 256 else "")
    )

    @fx.struct
    class Shared:
        hist: fx.Array[fx.Int32, HSZ]  # first: 16-byte aligned (vector reads)
        lst: fx.Array[fx.Int32, LST]  # the list: (key, id) pairs; later the token logits
        bl: fx.Array[fx.Int32, TOPK + 64]  # the 512 blocks, ascending
        pg: fx.Array[fx.Int32, TOPK]
        sg: fx.Array[fx.Int32, TOPK if slot_log2 else 16]
        cid: fx.Array[fx.Int32, CANDIDATES if GATHERED else 16]  # the candidate ids
        wred: fx.Array[fx.Int32, 64]
        cbuf: fx.Array[fx.Int32, 32]
        wc: fx.Array[fx.Int32, 128]
        tmp: fx.Array[fx.Int32, POPMAX + 64]
        ctl: fx.Array[fx.Int32, 16]

    @flyc.kernel(name=name, known_block_size=[NT, 1, 1])
    def kernel(
        scores: fx.Int64,
        candidates: fx.Int64,
        cand_out: fx.Int64,
        q: fx.Int64,
        q_scale: fx.Int64,
        weights: fx.Int64,
        kv: fx.Int64,
        block_table: fx.Int64,
        row_ends: fx.Int64,
        out: fx.Int64,
        page_stride: fx.Int64,
        bt_stride: fx.Int32,
        scores_stride: fx.Int32,
        reqs: fx.Int32,
        slots: fx.Int64,
        indptr: fx.Int64,
        lens: fx.Int64,
        valid: fx.Int64,
        slot_table: fx.Int64,
        slot_stride: fx.Int32,
    ):
        sm = fx.SharedAllocator().allocate(Shared).peek()
        hbase = _uniform(fx.Int32(fx.ptrtoint(sm.hist.ptr)))
        lbase = _uniform(fx.Int32(fx.ptrtoint(sm.lst.ptr)))
        tx = fx.thread_idx.x
        lane = tx & 63
        wave = _uniform(tx >> 6)
        col = lane & 31
        h = lane >> 5
        # workgroup w runs on XCD w % 8: a request's rows share that XCD's L2 (they rescore mostly the same keys)
        wg = fx.block_idx.x
        req = (wg // 8 // NN) * 8 + wg % 8
        row = req * NN + (wg // 8) % NN

        def res(addr, n):
            return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=n)

        def blk_reduce(vals, ops):
            """Workgroup reductions (``add`` / ``max`` / ``min``) of i32 values, uniform results."""
            for qq in range_constexpr(len(vals)):
                v = I(vals[qq])
                for m_ in (1, 2, 4, 8, 16, 32):
                    o_ = xor_lane(v, m_, lane)
                    v = v + o_ if ops[qq] == "add" else (fx.max(v, o_) if ops[qq] == "max" else fx.min(v, o_))
                if lane == 0:
                    _sts(sm.wred, qq * NW + wave, v)
            fx.gpu.barrier()
            outs = []
            for qq in range_constexpr(len(vals)):
                acc = I(sm.wred.ptr[qq * NW])
                for w_ in range_constexpr(1, NW):
                    x_ = I(sm.wred.ptr[qq * NW + w_])
                    acc = acc + x_ if ops[qq] == "add" else (fx.max(acc, x_) if ops[qq] == "max" else fx.min(acc, x_))
                outs.append(_uniform(acc))
            fx.gpu.barrier()
            return outs

        def zero_hist():
            for i_ in range_constexpr(NBIN // 4 // NT):
                _lds_store([0, 0, 0, 0], hbase + (tx + NT * i_) * 16, 16)
            if tx < 16:
                _lds_store([0, 0, 0, 0], hbase + NBIN * 4 + tx * 16, 16)

        def hist_add(idx, w):
            fx.atomic_add(fx.add_offset(sm.hist.ptr, idx), w, syncscope="workgroup")

        def scan_hist(need):
            """(bin, weight above it, its weight) of the bin holding the need-th largest unit of weight (1 <= need <=
            total); every wave computes it."""
            gl = 63 - lane
            ssum = I(0)
            for t_ in range_constexpr(G // 4):  # 16-byte reads, rotated by lane against bank conflicts
                v4 = _lds_load(4, hbase + (gl * G + 4 * ((lane + t_) & (G // 4 - 1))) * 4, 16)
                ssum = ssum + ((I(v4[0]) + I(v4[1])) + (I(v4[2]) + I(v4[3])))
            incl = wave_scan_incl(ssum)
            lstar = I(fx.math.cttz(_ballot(incl >= need)).to(I))
            excl = _readlane(incl - ssum, lstar)
            gs = I(63) - lstar
            c = (lane < G).select(I(sm.hist.ptr[gs * G + (G - 1) - (lane & (G - 1))]), I(0))
            cum = excl + wave_scan_incl(c)
            l2 = I(fx.math.cttz(_ballot(cum >= need)).to(I))
            return gs * G + (G - 1) - l2, _readlane(cum - c, l2), _readlane(c, l2)

        go = req < reqs
        if go:
            end = I(buffer_ops.buffer_load(res(row_ends + I64(row) * 4, 4), 0, vec_width=1, dtype=I, is_scalar=True))
            end = (end < I(0)).select(I(0), end)
            end = (end > I(NB * BLOCK)).select(I(NB * BLOCK), end)
            nb = (end + 7) // 8
            pin = end > I(0)
            lim = pin.select(nb - 1, nb) if SOURCE else nb  # blocks the stream reads (the source's newest: appended)
            sr = res(scores + I64(row) * I64(scores_stride) * 4, I64(scores_stride) * 4)
            orr = res(out + I64(row) * (TOPK * 4), TOPK * 4)
            rows_t = reqs * NN

            if const_expr(slot_log2 > 0):
                # the ragged lists: this row starts after the rows before it, each min(512, end) long (0 when not valid)
                vr = res(valid, I64(rows_t) * 4)
                er = res(row_ends, I64(rows_t) * 4)
                before = I(0)
                for qq in range_constexpr(MAX_ROWS // NT):
                    j_ = tx + qq * NT
                    e_j = I(buffer_ops.buffer_load(er, j_, vec_width=1, dtype=I))
                    v_j = I(buffer_ops.buffer_load(vr, j_, vec_width=1, dtype=I))
                    ec = (e_j < I(0)).select(I(0), e_j)
                    l_j = (v_j != I(0)).select((ec > I(TOPK)).select(I(TOPK), ec), I(0))
                    before = before + (j_ < row).select(l_j, I(0))
                start = blk_reduce([before], ["add"])[0]
                my_valid = I(buffer_ops.buffer_load(vr, row, vec_width=1, dtype=I, is_scalar=True)) != I(0)
                my_len = my_valid.select((end < I(TOPK)).select(end, I(TOPK)), I(0))
                ipr = res(indptr, I64(rows_t + 1) * 4)
                buffer_ops.buffer_store(start, ipr, row, mask=tx == 0)
                buffer_ops.buffer_store(start + my_len, ipr, rows_t, mask=(tx == 0) & (row == rows_t - 1))
                buffer_ops.buffer_store(my_len, res(lens, I64(rows_t) * 4), row, mask=tx == 0)

            if const_expr(GATHERED):
                cr = res(candidates + I64(row) * (CANDIDATES * 4), CANDIDATES * 4)
                nvid = I(0)
                for qq in range_constexpr(CANDIDATES // NT // 4):
                    v4 = Vec(buffer_ops.buffer_load(cr, tx * (CANDIDATES // NT) + qq * 4, vec_width=4, dtype=I))
                    for k_ in range_constexpr(4):
                        idv = I(v4[k_])
                        _sts(sm.cid, tx * (CANDIDATES // NT) + qq * 4 + k_, idv)
                        nvid = nvid + ((idv >= I(0)) & ((idv << 3) < end)).select(I(BLOCK), I(0))
                nvalid_c = blk_reduce([nvid], ["add"])[0]  # at least the row's valid token logits
                lim = I(CANDIDATES * BLOCK)

            # ---- 1. thresholds from a weighted sample (rows of more than CAPL blocks)
            exact = (nvalid_c <= I(CAPL)) if GATHERED else (lim <= I(CAPL))
            t_mid, t_a, t_c = I(INT_MIN + 1), I(INT_MIN + 1), I(INT_MIN + 1)
            if ~exact:
                nq = (lim + 3) >> 2
                mid_q = nq - (HQ + TQ)
                nmid = (mid_q > I(NT * SQ - HQ - TQ)).select(I(NT * SQ - HQ - TQ), mid_q)
                keys, wts = [], []
                for s_ in range_constexpr(SQ):
                    j = tx + s_ * NT
                    is_head = j < I(HQ)
                    is_tail = (j >= I(HQ)) & (j < I(HQ + TQ))
                    m = j - (HQ + TQ)
                    mm = (m < I(0)).select(I(0), m)
                    u0 = HQ + (mm * mid_q) // nmid
                    u1 = HQ + ((mm + 1) * mid_q) // nmid
                    hs = row * 0x45D9F3B + j * 0x2C1B3C6D + 12345
                    hs = ((hs >> 16) ^ hs) * 0x45D9F3B
                    hs = ((hs >> 16) ^ hs) * 0x45D9F3B
                    hs = ((hs >> 16) ^ hs) & 0x7FFFFFFF
                    span = u1 - u0
                    span = (span < I(1)).select(I(1), span)
                    quad = is_head.select(j, is_tail.select(nq - TQ + (j - HQ), u0 + hs % span))
                    live = is_head | is_tail | (m < nmid)
                    wts.append((is_head | is_tail).select(I(1), span))
                    vq = Vec(buffer_ops.buffer_load(sr, quad * 4, vec_width=4, dtype=F, mask=live))
                    for k_ in range_constexpr(4):
                        ok = live & (quad * 4 + k_ < lim)
                        keys.append(ok.select(_skey(F(vq[k_])), I(INT_MIN)))
                kmax, kmin, wsum = I(INT_MIN), I(0x7FFFFFFF), I(0)
                for t_ in range_constexpr(4 * SQ):
                    kk = keys[t_]
                    kmax = fx.max(kmax, kk)
                    kmin = fx.min(kmin, (kk == I(INT_MIN)).select(I(0x7FFFFFFF), kk))
                    wsum = wsum + (kk != I(INT_MIN)).select(wts[t_ // 4], I(0))
                pmax, pmin, wtot = blk_reduce([kmax, kmin, wsum], ["max", "min", "add"])

                def clampw(t):
                    return fx.max(fx.min(I(t), wtot), I(1))

                tm_, ta_, tc_ = clampw(TMID), clampw(TA), clampw(TC)
                sh = fx.max(_bitlen(pmax - pmin | 1) - NBITS, I(0))
                zero_hist()
                fx.gpu.barrier()
                for t_ in range_constexpr(4 * SQ):
                    kk = keys[t_]
                    hist_add((kk != I(INT_MIN)).select(_lsr(kk - pmin, sh), I(NBIN) + lane), wts[t_ // 4])
                fx.gpu.barrier()
                ba, _x0, _y0 = scan_hist(ta_)
                bc, abc, _y1 = scan_hist(tc_)
                fx.gpu.barrier()
                sh2 = fx.max(sh + _bitlen(bc - ba) - NBITS, I(0))
                lo = ba << sh
                zero_hist()
                fx.gpu.barrier()
                for t_ in range_constexpr(4 * SQ):
                    kk = keys[t_]
                    b_ = _lsr(kk - pmin, sh)
                    mem = (kk != I(INT_MIN)) & (b_ >= ba) & (b_ <= bc)
                    hist_add(mem.select(_lsr(kk - pmin - lo, sh2), I(NBIN) + lane), wts[t_ // 4])
                fx.gpu.barrier()
                sm_, _x1, _y2 = scan_hist(tm_ - abc)
                sa_, _x2, _y3 = scan_hist(ta_ - abc)
                sc_, _x3, _y4 = scan_hist(tc_ - abc)
                fx.gpu.barrier()
                t_mid = pmin + lo + (sm_ << sh2)
                t_a = pmin + lo + (sa_ << sh2)
                t_c = pmin + lo + (sc_ << sh2)

            # ---- 2. stream the maxima into the LDS list
            nit = (lim + (CH - 1)) // CH

            def load_chunk(i, ok):
                return [
                    buffer_ops.buffer_load(sr, i * CH + wave * SW + (v * 64 + lane) * 4, vec_width=4, dtype=F, mask=ok)
                    for v in range_constexpr(V)
                ]

            def chunk_keys(cur, base):
                ks = []
                for v in range_constexpr(V):
                    cv = Vec(cur[v])
                    for k_ in range_constexpr(4):
                        p_ = base + (v * 64 + lane) * 4 + k_
                        ks.append((p_ < lim).select(_skey(F(cv[k_])), I(INT_MIN)))
                return ks

            def stream(t_gt, k_eq, need_eq, counted):
                """Blocks whose key is above ``t_gt``, then the first ``need_eq`` whose key is ``k_eq`` (in id order),
                into the list (ascending ids); (entries, this thread's keys >= t_a, >= t_c, valid) (the last three
                when ``counted``)."""
                init = load_chunk(I(0), nit > I(0)) + [I(0), I(0), I(0), I(0), I(0)]
                for i, st in range(0, nit, 1, init=init):
                    cur = [st[v] for v in range_constexpr(V)]
                    run_gt, run_eq = _uniform(st[V]), _uniform(st[V + 1])
                    na_t, nc_t, nv_t = I(st[V + 2]), I(st[V + 3]), I(st[V + 4])
                    nxt = load_chunk(I(i) + 1, (I(i) + 1) < nit)
                    base = I(i) * CH + wave * SW
                    ks = chunk_keys(cur, base)
                    if const_expr(counted):
                        for kk in ks:
                            na_t = na_t + (kk >= t_a).select(I(1), I(0))
                            nc_t = nc_t + (kk >= t_c).select(I(1), I(0))
                            nv_t = nv_t + (kk != I(INT_MIN)).select(I(1), I(0))
                    gts = [kk > t_gt for kk in ks]
                    eqs = [(kk == k_eq) & (kk != I(INT_MIN)) for kk in ks]
                    excl, tots = [], []
                    wtot = I(0)
                    for v in range_constexpr(V):
                        c = I(0)
                        for k_ in range_constexpr(4):
                            c = c + gts[v * 4 + k_].select(I(1), I(0)) + eqs[v * 4 + k_].select(I(1 << 16), I(0))
                        inc = wave_scan_incl(c)
                        tv = _readlane(inc, 63)
                        excl.append(inc - c)
                        tots.append(tv)
                        wtot = wtot + tv
                    par = (I(i) & 1) * 16
                    if lane == 0:
                        _sts(sm.cbuf, par + wave, wtot)
                    fx.gpu.barrier()
                    pref, itot = I(0), I(0)
                    for w_ in range_constexpr(NW):
                        cw = _uniform(sm.cbuf.ptr[par + w_])
                        pref = pref + (wave > w_).select(cw, I(0))
                        itot = itot + cw
                    runv = pref
                    for v in range_constexpr(V):
                        p_ = runv + excl[v]
                        for k_ in range_constexpr(4):
                            e_ = v * 4 + k_
                            gtb = run_gt + (p_ & 0xFFFF)
                            eqb = run_eq + _lsr(p_, 16)
                            hit = gts[e_] | (eqs[e_] & (eqb < need_eq))
                            wp = gtb + fx.min(eqb, need_eq)
                            wp = (hit & (wp < I(CAP))).select(wp, I(CAP) + lane)
                            _lds_store([ks[e_], base + (v * 64 + lane) * 4 + k_], lbase + wp * 8, 8)
                            p_ = p_ + gts[e_].select(I(1), I(0)) + eqs[e_].select(I(1 << 16), I(0))
                        runv = runv + tots[v]
                    rs = yield nxt + [run_gt + (itot & 0xFFFF), run_eq + _lsr(itot, 16), na_t, nc_t, nv_t]
                fx.gpu.barrier()
                return _uniform(rs[V]) + fx.min(_uniform(rs[V + 1]), need_eq), I(rs[V + 2]), I(rs[V + 3]), I(rs[V + 4])

            cnt, na_t, nc_t, nv_t = stream(t_mid - 1, I(INT_MIN), I(0), True)
            n_a, n_c, n_v = blk_reduce([na_t, nc_t, nv_t], ["add", "add", "add"])
            good = (cnt <= I(CAPL)) & ((cnt >= I(K)) | (cnt == n_v))
            if ~good:
                use_c = (cnt > I(CAPL)) & (n_c >= I(K)) & (n_c <= I(CAPL))
                use_a = (cnt < I(K)) & (n_a >= I(K)) & (n_a <= I(CAPL))
                use_v = n_v <= I(CAPL)
                if use_c | use_a | use_v:
                    t2 = use_c.select(t_c, use_a.select(t_a, I(INT_MIN + 1)))
                    cnt2, _a2, _c2, _v2 = stream(t2 - 1, I(INT_MIN), I(0), False)
                    cnt = cnt2
                else:
                    # exact: three radix passes (11, 11, 10 bits of the key) find the K-th key, a last stream keeps
                    # the blocks above it and the first ties
                    need = I(K)
                    d0, d1, d2 = I(0), I(0), I(0)
                    for rnd in range_constexpr(3):
                        zero_hist()
                        fx.gpu.barrier()
                        for ci, st in range(0, nit, 1, init=load_chunk(I(0), nit > I(0))):
                            nxt = load_chunk(I(ci) + 1, (I(ci) + 1) < nit)
                            ks = chunk_keys([st[v] for v in range_constexpr(V)], I(ci) * CH + wave * SW)
                            for kk in ks:
                                u = kk ^ I(INT_MIN)
                                ok = kk != I(INT_MIN)
                                if const_expr(rnd == 0):
                                    idx = ok.select(_lsr(u, 21), I(NBIN) + lane)
                                elif const_expr(rnd == 1):
                                    idx = (ok & (_lsr(u, 21) == d0)).select(_lsr(u, 10) & 0x7FF, I(NBIN) + lane)
                                else:
                                    idx = (ok & (_lsr(u, 10) == ((d0 << 11) | d1))).select(u & 0x3FF, I(NBIN) + lane)
                                hist_add(idx, I(1))
                            yield nxt
                        fx.gpu.barrier()
                        dd, above, _p = scan_hist(need)
                        fx.gpu.barrier()
                        need = need - above
                        if const_expr(rnd == 0):
                            d0 = dd
                        elif const_expr(rnd == 1):
                            d1 = dd
                        else:
                            d2 = dd
                    kt0 = ((d0 << 21) | (d1 << 10) | d2) ^ I(INT_MIN)
                    cnt3, _a3, _c3, _v3 = stream(kt0, kt0, need, False)
                    cnt = cnt3
            n_list = fx.min(cnt, I(CAPL))

            # ---- 3. exact selects over the list
            def select_keys(keys, kk_):
                """(kt, need_eq, n): the kk_ best of ``keys`` (INT_MIN = none) are the keys above kt and the first
                need_eq equal to it (in list order); n = min(kk_, valid keys). kt = INT_MIN: every valid key."""
                lmax, lmin, lcnt = I(INT_MIN), I(0x7FFFFFFF), I(0)
                for kk in keys:
                    lmax = fx.max(lmax, kk)
                    lmin = fx.min(lmin, (kk == I(INT_MIN)).select(I(0x7FFFFFFF), kk))
                    lcnt = lcnt + (kk != I(INT_MIN)).select(I(1), I(0))
                kmax, kmin, nvalid = blk_reduce([lmax, lmin, lcnt], ["max", "min", "add"])
                kt, need_eq = I(INT_MIN), I(0)
                if nvalid > I(kk_):
                    bl_ = _bitlen(kmax - kmin | 1)

                    def do_round(sh_, pshift, rprev, need_r, first):
                        zero_hist()
                        fx.gpu.barrier()
                        for kk in keys:
                            dd_ = kk - kmin
                            mem = kk != I(INT_MIN)
                            if const_expr(not first):
                                mem = mem & (_lsr(dd_, pshift) == rprev)
                            off_ = _lsr(dd_, sh_) - (rprev << (pshift - sh_))
                            hist_add(mem.select(off_, I(NBIN) + lane), I(1))
                        fx.gpu.barrier()
                        r_ = scan_hist(need_r)
                        fx.gpu.barrier()
                        return r_

                    def brute(rv, sh_, need_r, pop):
                        if tx == 0:
                            _sts(sm.ctl, 2, I(0))
                        fx.gpu.barrier()
                        for kk in keys:
                            if (kk != I(INT_MIN)) & (_lsr(kk - kmin, sh_) == rv):
                                pp = I(fx.atomic_add(fx.add_offset(sm.ctl.ptr, I(2)), I(1), syncscope="workgroup"))
                                _sts(sm.tmp, pp, kk)
                        fx.gpu.barrier()
                        if tx < pop:
                            mine = I(sm.tmp.ptr[tx])
                            for qq, sq in range(0, pop, 1, init=[I(0), I(0)]):
                                tq = I(sm.tmp.ptr[I(qq)])
                                rq = yield [sq[0] + (tq > mine).select(I(1), I(0)), sq[1] + (tq == mine).select(I(1), I(0))]
                            gq, eq_ = I(rq[0]), I(rq[1])
                            if (gq < need_r) & (need_r <= gq + eq_):
                                _sts(sm.ctl, 3, mine)
                                _sts(sm.ctl, 4, need_r - gq)
                        fx.gpu.barrier()
                        r_ = (_uniform(sm.ctl.ptr[3]), _uniform(sm.ctl.ptr[4]))
                        fx.gpu.barrier()
                        return r_

                    sh0 = fx.max(bl_ - NBITS, I(0))
                    b0, a0, p0 = do_round(sh0, bl_, I(0), I(kk_), True)
                    n0 = I(kk_) - a0
                    fin = I(0)
                    if (sh0 == I(0)) | (p0 <= I(POPMAX)):
                        if sh0 == I(0):
                            kt, need_eq = kmin + b0, n0
                        else:
                            kt, need_eq = brute(b0, sh0, n0, p0)
                        fin = I(1)
                    if fin == I(0):
                        sh1 = fx.max(sh0 - NBITS, I(0))
                        b1, a1, p1 = do_round(sh1, sh0, b0, n0, False)
                        r1 = (b0 << (sh0 - sh1)) + b1
                        n1 = n0 - a1
                        if (sh1 == I(0)) | (p1 <= I(POPMAX)):
                            if sh1 == I(0):
                                kt, need_eq = kmin + r1, n1
                            else:
                                kt, need_eq = brute(r1, sh1, n1, p1)
                            fin = I(1)
                        if fin == I(0):
                            b2, a2, _p2 = do_round(I(0), sh1, r1, n1, False)
                            kt, need_eq = kmin + ((r1 << sh1) + b2), n1 - a2
                return kt, need_eq, fx.min(nvalid, I(kk_))

            def compact(keys, kt, need_eq, emit):
                """Ordered compaction: ``emit(q, selected, rank)`` for every key (list index q * NT + tx)."""
                mgs, mes = [], []
                for qq in range_constexpr(len(keys)):
                    mg = _ballot(keys[qq] > kt)
                    me = _ballot((keys[qq] == kt) & (keys[qq] != I(INT_MIN)))
                    mgs.append(mg)
                    mes.append(me)
                    _sts(sm.wc, qq * NW + wave, _popc(mg) + (_popc(me) << 16))
                fx.gpu.barrier()
                nflat = len(keys) * NW
                incl = wave_scan_incl((lane < I(nflat)).select(I(sm.wc.ptr[lane]), I(0)))
                for qq in range_constexpr(len(keys)):
                    f_ = qq * NW + wave
                    pk = (f_ == I(0)).select(I(0), _readlane(incl, fx.max(f_ - 1, I(0))))
                    gb = (pk & 0xFFFF) + _lane_prefix(mgs[qq])
                    eb = _lsr(pk, 16) + _lane_prefix(mes[qq])
                    is_gt = keys[qq] > kt
                    is_eq = (keys[qq] == kt) & (keys[qq] != I(INT_MIN))
                    emit(qq, is_gt | (is_eq & (eb < need_eq)), gb + fx.min(eb, need_eq))
                fx.gpu.barrier()

            def list_keys(n, per):
                return [
                    ((qq * NT + tx) < n).select(I(sm.lst.ptr[2 * (qq * NT + tx)]), I(INT_MIN))
                    for qq in range_constexpr(per)
                ]

            def list_id(qq):
                return I(sm.lst.ptr[2 * (qq * NT + tx) + 1])

            def emit_block(qq, sel, rank):
                if sel:
                    _sts(sm.bl, rank, list_id(qq))

            if const_expr(GATHERED):
                tkc = list_keys(n_list, PER)
                ktc, nec, ntc = select_keys(tkc, TOPK)
                sresc = res(slots, I64(rows_t) * (TOPK * 4))
                sgrc = res(slot_table + I64(req) * I64(slot_stride) * 4, I64(slot_stride) * 4)

                def emit_gathered(qq, sel, rank):
                    e_ = list_id(qq)
                    pos_e = (I(sm.cid.ptr[e_ >> 3]) << 3) | (e_ & 7)
                    buffer_ops.buffer_store(pos_e, orr, rank, mask=sel)
                    if const_expr(slot_log2 > 0):
                        sgv = I(buffer_ops.buffer_load(sgrc, pos_e >> slot_log2, vec_width=1, dtype=I))
                        slot = (sgv << slot_log2) | (pos_e & ((1 << slot_log2) - 1))
                        buffer_ops.buffer_store(slot, sresc, start + rank, mask=sel & my_valid)

                compact(tkc, ktc, nec, emit_gathered)
                for qq in range_constexpr(TOPK // NT):
                    p_ = tx + qq * NT
                    buffer_ops.buffer_store(I(-1), orr, p_, mask=p_ >= ntc)
            if const_expr(SOURCE):
                # the 2047 best others, then the newest block (the highest id): the candidate list
                cor = res(cand_out + I64(row) * (CANDIDATES * 4), CANDIDATES * 4)
                ck = list_keys(n_list, PER)
                kt2, ne2, n2 = select_keys(ck, K)

                def emit_cand(qq, sel, rank):
                    buffer_ops.buffer_store(list_id(qq), cor, rank, mask=sel)

                compact(ck, kt2, ne2, emit_cand)
                ncand = n2 + pin.select(I(1), I(0))
                buffer_ops.buffer_store(nb - 1, cor, n2, mask=(tx == 0) & pin)
                for qq in range_constexpr(CANDIDATES // NT):
                    p_ = tx + qq * NT
                    buffer_ops.buffer_store(I(-1), cor, p_, mask=p_ >= ncand)
                xn = F(buffer_ops.buffer_load(sr, fx.max(nb - 1, I(0)), vec_width=1, dtype=F))
                if (tx == 0) & pin:
                    _lds_store([_skey(xn), nb - 1], lbase + n_list * 8, 8)
                fx.gpu.barrier()
                n_list = n_list + pin.select(I(1), I(0))
            if const_expr(not GATHERED):
                bk = list_keys(n_list, PER)
                kblk, neb, nsel = select_keys(bk, TOPK)
                compact(bk, kblk, neb, emit_block)

            if const_expr(not GATHERED):
                # ---- 4. pages (and attention slot pages) of the 512 blocks; q and weights
                btr = res(block_table + I64(req) * I64(bt_stride) * 4, I64(bt_stride) * 4)
                qr = res(q + I64(row) * (H * 64), H * 64)
                qsw = I(buffer_ops.buffer_load(res(q_scale + I64(row) * (H * 4), H * 4), col, vec_width=1, dtype=I))
                qv = [
                    Vec(buffer_ops.buffer_load(qr, (col * 64 + kb * 32 + h * 16) // 4, vec_width=4, dtype=I))
                    for kb in range_constexpr(2)
                ]
                sa = [(qsw >> ((2 * kb + h) * 8)) & 0xFF for kb in range_constexpr(2)]
                wr_ = res(weights + I64(row) * (H * 4), H * 4)
                wv = []
                for j in range_constexpr(4):
                    v4 = Vec(buffer_ops.buffer_load(wr_, 8 * j + 4 * h, vec_width=4, dtype=F))
                    wv += [F(v4[0]), F(v4[1]), F(v4[2]), F(v4[3])]
                if const_expr(slot_log2 > 0):
                    sgr = res(slot_table + I64(req) * I64(slot_stride) * 4, I64(slot_stride) * 4)
                pre = []
                for qq in range_constexpr(TOPK // NT):
                    i_ = tx + qq * NT
                    idb = I(sm.bl.ptr[(i_ < nsel).select(i_, I(0))])
                    pgv = I(buffer_ops.buffer_load(btr, (idb << 3) >> LOGP, vec_width=1, dtype=I))
                    sgv = I(0)
                    if const_expr(slot_log2 > 0):
                        sgv = I(buffer_ops.buffer_load(sgr, (idb << 3) >> slot_log2, vec_width=1, dtype=I))
                    pre.append((i_, idb, pgv, sgv))
                for i_, idb, pgv, sgv in pre:
                    _sts(sm.bl, i_, idb)
                    _sts(sm.pg, i_, pgv)
                    if const_expr(slot_log2 > 0):
                        _sts(sm.sg, i_, sgv)
                fx.gpu.barrier()

                # ---- 5. the tokens of the 512 blocks scored again: 4 blocks (32 tokens) a tile, logits to LDS
                ntiles = (nsel + 3) // 4

                def rs_addr(tile):
                    bi_ = tile * 4 + (col >> 3)
                    pos = (I(sm.bl.ptr[bi_]) << 3) | (col & 7)
                    ok = (bi_ < nsel) & (pos < end)
                    page = I(sm.pg.ptr[bi_])
                    within = pos & 31
                    a0 = (
                        kv
                        + page.to(I64) * page_stride
                        + (((pos & (P - 1)) >> 5) << 11).to(I64)
                        + (h * 512 + (within << 4)).to(I64)
                    )
                    a2 = (
                        kv
                        + page.to(I64) * page_stride
                        + (P * 64 + ((pos & (P - 1)) >> 5) * 128 + h * 64 + (within << 1)).to(I64)
                    )
                    return ok, a0, a2

                def rs_load(a0, a2):
                    return (
                        Vec(fx.generic_load(gptr(a0), dtype=I, count=4)),
                        Vec(fx.generic_load(gptr(a0 + 1024), dtype=I, count=4)),
                        I(fx.Int16(fx.generic_load(gptr(a2, 2, T.i16), dtype=fx.Int16)).to(I)) & 0xFFFF,
                    )

                def rs_score(tile, ok, kd0, kd1, ksw):
                    acc = mfma_fp4(qv[0], kd0, Vec.filled(16, 0.0, F), sa[0], ksw, 0)
                    acc = mfma_fp4(qv[1], kd1, acc, sa[1], ksw, 1)
                    _sts(sm.lst, tile * 32 + col, ok.select(token_logit(acc, wv), F(NEG_INF)).bitcast(I))

                for t0 in range_constexpr(0, TPW, FL):
                    if I(t0 * NW) < ntiles:
                        info = [rs_addr((t0 + i_) * NW + wave) for i_ in range_constexpr(FL)]
                        kts = [rs_load(info[i_][1], info[i_][2]) for i_ in range_constexpr(FL)]
                        for i_ in range_constexpr(FL):
                            rs_score((t0 + i_) * NW + wave, info[i_][0], kts[i_][0], kts[i_][1], kts[i_][2])
                fx.gpu.barrier()

                # ---- 6. the 512 best tokens among those at or above the 512th block's key
                ntok = nsel * BLOCK
                tk = []
                for qq in range_constexpr(PERT):
                    e_ = qq * NT + tx
                    kk = _skey(F(I(sm.lst.ptr[e_]).bitcast(F)))
                    tk.append(((e_ < ntok) & (kk >= kblk)).select(kk, I(INT_MIN)))
                ktt, net, ntot = select_keys(tk, TOPK)
                sres = res(slots, I64(rows_t) * (TOPK * 4))

                def emit_tok(qq, sel, rank):
                    e_ = qq * NT + tx
                    pos_e = (I(sm.bl.ptr[e_ >> 3]) << 3) | (e_ & 7)
                    buffer_ops.buffer_store(pos_e, orr, rank, mask=sel)
                    if const_expr(slot_log2 > 0):
                        slot = (I(sm.sg.ptr[e_ >> 3]) << slot_log2) | (pos_e & ((1 << slot_log2) - 1))
                        buffer_ops.buffer_store(slot, sres, start + rank, mask=sel & my_valid)

                compact(tk, ktt, net, emit_tok)
                for qq in range_constexpr(TOPK // NT):
                    p_ = tx + qq * NT
                    buffer_ops.buffer_store(I(-1), orr, p_, mask=p_ >= ntot)

    @flyc.jit
    def launch(
        scores: fx.Int64,
        candidates: fx.Int64,
        cand_out: fx.Int64,
        q: fx.Int64,
        q_scale: fx.Int64,
        weights: fx.Int64,
        kv: fx.Int64,
        block_table: fx.Int64,
        row_ends: fx.Int64,
        out: fx.Int64,
        page_stride: fx.Int64,
        bt_stride: fx.Int32,
        scores_stride: fx.Int32,
        reqs: fx.Int32,
        slots: fx.Int64,
        indptr: fx.Int64,
        lens: fx.Int64,
        valid: fx.Int64,
        slot_table: fx.Int64,
        slot_stride: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            scores,
            candidates,
            cand_out,
            q,
            q_scale,
            weights,
            kv,
            block_table,
            row_ends,
            out,
            page_stride,
            bt_stride,
            scores_stride,
            reqs,
            slots,
            indptr,
            lens,
            valid,
            slot_table,
            slot_stride,
        ).launch(grid=(fx.Int64(groups), 1, 1), block=(NT, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
