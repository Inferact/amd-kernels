# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Per-row top-512 of the prefill indexer's logits over each row's window ``[ks, ke)`` (gfx950, FlyDSL), in one launch.

One workgroup per row runs three phases:
1. Threshold: a weighted sample of the window (its last TAILB and first HEADB 64-key blocks exactly, plus stratified
   jittered 64-key blocks of the middle) gives the values above which about TMID, TA and TC of the window's keys lie
   (one 12-bit round over the sample's range, one over the first round's bins from TA's to TC's). Windows of at most
   CAP keys skip it: the list is the window.
2. Stream: one nontemporal read of the window (one chunk prefetched) keeps every value >= the threshold in an LDS list,
   ascending in position by construction. Each wave owns a contiguous slice of every chunk, and the waves' counts are
   exchanged through LDS once per chunk. The stream also counts the keys above two more sampled thresholds (TA keys,
   TC keys): a row whose list misses [K, CAP] streams once more at whichever of them fits.
3. Select: the list is moved to registers, and its exact 512th largest key is found. That takes one 12-bit radix round
   over the list's value range, then a second round or a brute-force rank of the few entries sharing the final bin. The
   selected positions are written ascending by one ordered compaction, ties going to the smaller position.

A row whose lists all miss [K, CAP] takes three radix passes over the window itself and an ordered emit instead: slow,
rare (mostly -inf or block-structured rows), never wrong.

The sample, the stream loop, its counted second pass and the select are the threshold / stream / retry / select launches
of ``indexer/mxfp4_prefill_topk_d128_h32_top2048``, at K = 512 and fused into one launch with the list kept in LDS.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import rocdl
from flydsl.expr.primitive import range_constexpr
from flydsl.expr.typing import T, as_ir_value

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

I, F, I64 = fx.Int32, fx.Float32, fx.Int64
INT_MIN = -2147483648
KMAXV = 0x7FFFFFFF
K = 512
CAP = 2048  # LDS list entries
NBIN = 4096
HSZA = 4608  # histogram words (4096 bins + 64 dummy, padded one word per 64, a multiple of 512)
HEADB = 4  # exact head blocks of the sample (64 keys each)
TAILB = 32  # exact tail blocks
NBMID = 128  # stratified middle blocks at most (the width sweep of SDIV)
NBALL = NBMID + HEADB + TAILB
SDIV = 40  # middle sample L / SDIV keys (>= 2048): keeps 131K-206K-key rows off the fallback (benchmark --case)
TMID = 1152  # sampled keys above the threshold the stream aims for: between K and CAP
TA, TC = 2304, 576  # the counted thresholds for a second stream after a miss (more / fewer keys than TMID)
NT = 512  # threads of the workgroup a row
V = 4  # 16-byte loads a lane per wave slice of a stream chunk
NC_ST = 2  # cache modifier of the stream loads (nontemporal)
POPMAX = 64  # a select bin of at most this many keys is ranked by brute force instead of another round
assert HSZA > NBIN + 63 + ((NBIN + 63) >> 6), "the padded histogram holds every bin and the 64 dummy bins"
assert CAP % NT == 0 and HSZA % NT == 0, "the list and the histogram split evenly over the threads"
assert K <= TC < TMID < TA and TMID <= CAP, "the stream aims inside [K, CAP], the counted retries either side of it"


def _update_dpp(old, src, ctrl, row_mask, bank_mask):
    return rocdl.update_dpp(I.ir_type, I(old).ir_value(), I(src).ir_value(), ctrl, row_mask, bank_mask, False)


def _readlane(v, lane):
    return I(rocdl.readlane(T.i32, I(v), I(lane)))


def _uniform(v):
    return I(rocdl.readfirstlane(T.i32, I(v)))


def _ballot(pred):
    return I64(rocdl.ballot(T.i64, pred))


def _popc(mask):
    return I(fx.math.ctpop(mask).to(I))


def _lane_prefix(mask):
    lo = mask.to(I)
    hi = (mask >> I64(32)).to(I)
    below_lo = I(rocdl.mbcnt_lo(T.i32, as_ir_value(lo), as_ir_value(I(0))))
    return I(rocdl.mbcnt_hi(T.i32, as_ir_value(hi), as_ir_value(below_lo)))


def _key_to_float(key):
    return (key < 0).select(key ^ I(0x7FFFFFFF), key).bitcast(F)


def _float_to_key(x):
    bits = (F(x) + 0.0).bitcast(I)
    return (bits < 0).select(bits ^ I(0x7FFFFFFF), bits)


def _sts(field, idx, v):
    field.ptr[idx] = v


def _wave_scan(v, op):
    v = I(v)
    if op == "add":
        old = I(0)
    for kk in (1, 2, 4, 8):
        o = _update_dpp(old if op == "add" else v, v, 0x110 + kk, 0xF, 0xF)
        v = v + I(o) if op == "add" else (fx.max(v, I(o)) if op == "max" else fx.min(v, I(o)))
    for ctrl, rmask in ((0x142, 0xA), (0x143, 0xC)):
        o = _update_dpp(old if op == "add" else v, v, ctrl, rmask, 0xF)
        v = v + I(o) if op == "add" else (fx.max(v, I(o)) if op == "max" else fx.min(v, I(o)))
    return v


def _lsr(x, s):
    if isinstance(s, int):
        return x if s == 0 else (x >> s) & ((1 << (32 - s)) - 1)
    return (s == 0).select(x, (x >> s) & ((I(1) << (I(32) - s)) - 1))


def _pad(b):
    return b + (b >> 6)


def _zero_hist(smem, tx, nt):
    for i in range_constexpr(HSZA // nt):
        _sts(smem.hist, tx + nt * i, I(0))


def _hist_add(smem, idx, w):
    fx.atomic_add(fx.add_offset(smem.hist.ptr, _pad(idx)), w, syncscope="workgroup")


def _scan_hist(smem, lane, need_):
    """(bin, weight above, weight of the bin) of the bin holding the need_-th largest unit of weight."""
    ssum = I(smem.hist.ptr[(63 - lane) * 65])
    for t in range_constexpr(1, 64):
        ssum = ssum + I(smem.hist.ptr[(63 - lane) * 65 + t])
    incl = _wave_scan(ssum, "add")
    hit = _ballot(incl >= need_)
    lstar = I(fx.math.cttz(hit).to(I))
    excl = _readlane(incl - ssum, lstar)
    cbase = (63 - lstar) * 64
    c = I(smem.hist.ptr[cbase + (63 - lane) + (63 - lstar)])
    incl2 = _wave_scan(c, "add")
    cum = excl + incl2
    hit2 = _ballot(cum >= need_)
    l2 = I(fx.math.cttz(hit2).to(I))
    return cbase + 63 - l2, _readlane(cum - c, l2), _readlane(c, l2)


def _blk_reduce(smem, wave, nw, vals, ops):
    for q in range_constexpr(len(vals)):
        _sts(smem.wred, q * nw + wave, _readlane(_wave_scan(vals[q], ops[q]), 63))
    fx.gpu.barrier()
    outs = []
    for q in range_constexpr(len(vals)):
        acc = I(smem.wred.ptr[q * nw])
        for w in range_constexpr(1, nw):
            x = I(smem.wred.ptr[q * nw + w])
            acc = acc + x if ops[q] == "add" else (fx.max(acc, x) if ops[q] == "max" else fx.min(acc, x))
        outs.append(_uniform(acc))
    fx.gpu.barrier()
    return outs


def _sample_row(rsrc, row, ks, ke, ks_al, L, wave, g, l16, nw):
    """Keys (ordered ints, INT_MIN = absent) and weights of the row sample: the last TAILB and first HEADB blocks of
    the window at weight 1 and stratified jittered blocks of the middle at the weight of the blocks each stands for."""
    span = (ke - ks_al + 63) // 64
    mid_n = fx.max(span - HEADB - TAILB, I(1))
    ns = fx.max(I(2048), L // SDIV)
    nb_mid = fx.min(fx.min((ns + 63) // 64, I(NBMID)), mid_n)
    wmid = fx.max(mid_n // nb_mid, I(1))
    nlive = nb_mid + HEADB + TAILB
    nls = (NBALL + nw * 4 - 1) // (nw * 4)
    keys, wts = [], []
    for t in range_constexpr(nls):
        j = t * (nw * 4) + wave * 4 + g
        u0 = HEADB + (j * mid_n) // nb_mid
        wb = HEADB + ((j + 1) * mid_n) // nb_mid - u0
        h = row * 0x45D9F3B + j * 0x2C1B3C6D + 12345
        h = ((h >> 16) ^ h) * 0x45D9F3B
        h = ((h >> 16) ^ h) * 0x45D9F3B
        h = ((h >> 16) ^ h) & 0x7FFFFFFF
        is_mid = j < nb_mid
        is_head = (j >= nb_mid) & (j < nb_mid + HEADB)
        blk = is_mid.select(u0 + h % fx.max(wb, I(1)), is_head.select(j - nb_mid, span - TAILB + (j - nb_mid - HEADB)))
        wj = is_mid.select(wmid, I(1))
        live = j < nlive
        start = ks_al + blk * 64
        v = fx.Vector(buffer_ops.buffer_load(rsrc, start + l16 * 4, vec_width=4, dtype=F, mask=live))
        for k in range_constexpr(4):
            e = start + l16 * 4 + k
            ok = live & (e >= ks) & (e < ke)
            keys.append(ok.select(_float_to_key(v[k]), I(INT_MIN)))
        wts.append(wj)
    return keys, wts


def _thresholds(smem, tx, lane, wave, nt, keys, wts, t_mid, t_a, t_c):
    """(thr_mid, thr_a, thr_c) floats whose sampled weight above them is t_mid / t_a / t_c (t_c < t_mid < t_a): one
    12-bit round over the sample's value range, then one 12-bit round over the first round's bins from thr_a's to
    thr_c's, which resolves all three."""
    nw = nt // 64
    nk = len(keys)
    kmax = keys[0]
    kmin = (keys[0] == INT_MIN).select(I(KMAXV), keys[0])
    for t in range_constexpr(1, nk):
        kmax = fx.max(kmax, keys[t])
        kmin = fx.min(kmin, (keys[t] == INT_MIN).select(I(KMAXV), keys[t]))
    wsum = I(0)
    for t in range_constexpr(nk):
        wsum = wsum + (keys[t] != INT_MIN).select(wts[t // 4], I(0))
    pmax, pmin, wtot = _blk_reduce(smem, wave, nw, [kmax, kmin, wsum], ["max", "min", "add"])
    t_mid = fx.max(fx.min(t_mid, wtot), I(1))
    t_a = fx.max(fx.min(t_a, wtot), I(1))
    t_c = fx.max(fx.min(t_c, wtot), I(1))
    dmax = pmax - pmin
    bl = I(32) - I(fx.math.ctlz(dmax | 1).to(I))
    sh = fx.max(bl - 12, I(0))
    _zero_hist(smem, tx, nt)
    fx.gpu.barrier()
    for t in range_constexpr(nk):
        kk = keys[t]
        _hist_add(smem, (kk != INT_MIN).select(_lsr(kk - pmin, sh), I(NBIN) + lane), wts[t // 4])
    fx.gpu.barrier()
    ba, _, _ = _scan_hist(smem, lane, t_a)
    bc, abc, _ = _scan_hist(smem, lane, t_c)
    fx.gpu.barrier()
    nb = bc - ba + 1
    sh2 = fx.max(sh + (I(32) - I(fx.math.ctlz(nb - 1).to(I))) - 12, I(0))
    lo = ba << sh
    _zero_hist(smem, tx, nt)
    fx.gpu.barrier()
    for t in range_constexpr(nk):
        kk = keys[t]
        b = _lsr(kk - pmin, sh)
        mem = (kk != INT_MIN) & (b >= ba) & (b <= bc)
        _hist_add(smem, mem.select(_lsr(kk - pmin - lo, sh2), I(NBIN) + lane), wts[t // 4])
    fx.gpu.barrier()
    sm, _, _ = _scan_hist(smem, lane, t_mid - abc)
    sa, _, _ = _scan_hist(smem, lane, t_a - abc)
    sc, _, _ = _scan_hist(smem, lane, t_c - abc)
    fx.gpu.barrier()
    return (_key_to_float(pmin + lo + (sm << sh2)), _key_to_float(pmin + lo + (sa << sh2)),
            _key_to_float(pmin + lo + (sc << sh2)))


# =====================================================================================================================
# one launch: threshold, stream into the LDS list, select
# =====================================================================================================================
@launcher
def compile_topk():
    NW = NT // 64
    CH = NT * 4 * V
    SW = V * 256
    LSZ = CAP + 64
    PER = CAP // NT
    NCH = NT * 4

    @fx.struct
    class Shared:
        lkey: fx.Array[fx.Int32, LSZ]
        lidx: fx.Array[fx.Int32, LSZ]
        cbuf: fx.Array[fx.Int32, 32]
        hist: fx.Array[fx.Int32, HSZA]
        wred: fx.Array[fx.Int32, 64]
        wc: fx.Array[fx.Int32, PER * NW + 64]
        tmp: fx.Array[fx.Int32, POPMAX + 64]
        wsum: fx.Array[fx.Int32, 16]
        ctl: fx.Array[fx.Int32, 16]

    @flyc.kernel(name="mxfp4_prefill_topk_d128_h32_top512", known_block_size=[NT, 1, 1])
    def ktopk(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_out: fx.Int64, i64_stride: fx.Int64,
              i32_out_stride: fx.Int32, arg_order: fx.Int64):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = _uniform(tx // 64)
        g = lane // 16
        l16 = lane % 16
        row = I(fx.block_idx.x)
        if arg_order != I64(0):
            order_r = buffer_ops.create_buffer_resource_from_addr(arg_order)
            row = _uniform(buffer_ops.buffer_load(order_r, row, vec_width=1, dtype=I))
        smem = fx.SharedAllocator().allocate(Shared).peek()
        hist_add1 = lambda idx: _hist_add(smem, idx, I(1))
        scan_hist_ = lambda need: _scan_hist(smem, lane, need)
        blk_reduce_ = lambda vals, ops: _blk_reduce(smem, wave, NW, vals, ops)

        ks_r = buffer_ops.create_buffer_resource_from_addr(arg_ks)
        ke_r = buffer_ops.create_buffer_resource_from_addr(arg_ke)
        # 64-bit row bases: a logits or out tile can pass 2 GiB (offsets within a row are 32-bit)
        out_r = buffer_ops.create_buffer_resource_from_addr(arg_out + I64(row) * I64(i32_out_stride) * 4,
                                                            num_records_bytes=K * 4)
        ks = _uniform(buffer_ops.buffer_load(ks_r, row, vec_width=1, dtype=I))
        ke = _uniform(buffer_ops.buffer_load(ke_r, row, vec_width=1, dtype=I))
        L = ke - ks
        ks_al = ks & I(-64)
        exact = L <= CAP
        rsrc = buffer_ops.create_buffer_resource_from_addr(arg_lg + I64(row) * i64_stride * 4,
                                                           num_records_bytes=i64_stride * 4)

        # 1. threshold: thr_mid aims at TMID keys above it; thr_a (TA, lower) and thr_c (TC, higher) are counted
        # exactly in the stream so that a miss can stream again at one known to fit
        thr = F(float("-inf"))
        thr_a = F(float("-inf"))
        thr_c = F(float("-inf"))
        if ~exact:
            skeys, swts = _sample_row(rsrc, row, ks, ke, ks_al, L, wave, g, l16, NW)
            thr, thr_a, thr_c = _thresholds(smem, tx, lane, wave, NT, skeys, swts, I(TMID), I(TA), I(TC))

        # 2. stream: the window once, keys >= thr into the LDS list (ascending in position)
        nit = (ke - ks_al + (CH - 1)) // CH
        wlen = L.bitcast(fx.Uint32)

        def load_chunk(i, ok):
            return [buffer_ops.buffer_load(rsrc, ks_al + i * CH + wave * SW + (v * 64 + lane) * 4, vec_width=4, dtype=F,
                                           cache_modifier=NC_ST, mask=ok) for v in range_constexpr(V)]

        def stream(t_list, counted):
            """Keys >= t_list into the LDS list; returns (count, this thread's keys >= thr_a, >= thr_c) (the last two
            only when ``counted``)."""
            for i, state in range(0, nit, 1, init=load_chunk(I(0), nit > 0) + [I(0), I(0), I(0)]):
                cur = [fx.Vector(state[v]) for v in range_constexpr(V)]
                run0 = _uniform(state[V])
                na_t = I(state[V + 1])
                nc_t = I(state[V + 2])
                nxt = load_chunk(I(i) + 1, (I(i) + 1) < nit)
                base = ks_al + I(i) * CH + wave * SW
                xs = [F(cur[v][k]) for v in range_constexpr(V) for k in range_constexpr(4)]
                if (I(i) == 0) | (I(i) == nit - 1):
                    xs = [((base + (q // 4 * 64 + lane) * 4 + q % 4 - ks).bitcast(fx.Uint32) < wlen)
                          .select(xs[q], F(float("nan"))) for q in range_constexpr(V * 4)]
                if fx.const_expr(counted):
                    for q in range_constexpr(V * 4):
                        na_t = na_t + (xs[q] >= thr_a).select(I(1), I(0))
                        nc_t = nc_t + (xs[q] >= thr_c).select(I(1), I(0))
                hv, incls, tots = [], [], []
                wtot = I(0)
                for v in range_constexpr(V):
                    hk = []
                    cl = I(0)
                    for k in range_constexpr(4):
                        hh = xs[v * 4 + k] >= t_list
                        hk.append(hh)
                        cl = cl + hh.select(I(1), I(0))
                    incl = _wave_scan(cl, "add")
                    tv = _readlane(incl, 63)
                    hv.append(hk)
                    incls.append(incl - cl)
                    tots.append(tv)
                    wtot = wtot + tv
                par = (I(i) & 1) * 16
                if lane == 0:
                    _sts(smem.cbuf, par + wave, wtot)
                fx.gpu.barrier()
                pref = I(0)
                itot = I(0)
                for w in range_constexpr(NW):
                    cw = _uniform(smem.cbuf.ptr[par + w])
                    pref = pref + (wave > w).select(cw, I(0))
                    itot = itot + cw
                runv = run0 + pref
                for v in range_constexpr(V):
                    pos = runv + incls[v]
                    for k in range_constexpr(4):
                        wp = (hv[v][k] & (pos < CAP)).select(pos, I(CAP) + lane)
                        _sts(smem.lidx, wp, base + (v * 64 + lane) * 4 + k)
                        _sts(smem.lkey, wp, xs[v * 4 + k].bitcast(I))
                        pos = pos + hv[v][k].select(I(1), I(0))
                    runv = runv + tots[v]
                res = yield [nxt[v] for v in range_constexpr(V)] + [run0 + itot, na_t, nc_t]
            fx.gpu.barrier()
            return _uniform(res[V]), I(res[V + 1]), I(res[V + 2])

        count, na_t, nc_t = stream(thr, True)
        # a miss streams again at the counted threshold whose exact count fits the list
        n_a, n_c = blk_reduce_([na_t, nc_t], ["add", "add"])
        use_c = (count > CAP) & (n_c >= K) & (n_c <= CAP)
        use_a = (count < K) & (n_a >= K) & (n_a <= CAP)
        if (~exact) & (use_c | use_a):
            count, _, _ = stream(use_c.select(thr_c, thr_a), False)

        # 3. select
        good = exact | ((count >= K) & (count <= CAP))
        if good:
            N = fx.min(count, I(CAP))
            need0 = fx.min(N, I(K))
            keys, idxs = [], []
            for q in range_constexpr(PER):
                okq = (q * NT + tx) < N
                keys.append(okq.select(_float_to_key(I(smem.lkey.ptr[q * NT + tx]).bitcast(F)), I(INT_MIN)))
                idxs.append(I(smem.lidx.ptr[q * NT + tx]) - ks)
            all_sel = N <= K
            kt = I(INT_MIN)
            need_eq = I(0)
            if ~all_sel:
                lmax = keys[0]
                lmin = (keys[0] == INT_MIN).select(I(KMAXV), keys[0])
                for q in range_constexpr(1, PER):
                    lmax = fx.max(lmax, keys[q])
                    lmin = fx.min(lmin, (keys[q] == INT_MIN).select(I(KMAXV), keys[q]))
                kmax, kmin = blk_reduce_([lmax, lmin], ["max", "min"])
                dmax = kmax - kmin
                bl = I(32) - I(fx.math.ctlz(dmax | 1).to(I))

                def do_round(sh, P, Rprev, need_r, first_round):
                    _zero_hist(smem, tx, NT)
                    fx.gpu.barrier()
                    for q in range_constexpr(PER):
                        dd = keys[q] - kmin
                        member = keys[q] != INT_MIN
                        if not first_round:
                            member = member & (_lsr(dd, P) == Rprev)
                        off_ = _lsr(dd, sh) - (Rprev << (P - sh))
                        hist_add1(member.select(off_, I(NBIN) + lane))
                    fx.gpu.barrier()
                    bq, aq, pq = scan_hist_(need_r)
                    fx.gpu.barrier()
                    return bq, aq, pq

                def brute(Rv, sh, need_r, pop):
                    if tx == 0:
                        _sts(smem.ctl, 2, I(0))
                    fx.gpu.barrier()
                    for q in range_constexpr(PER):
                        mem3 = (keys[q] != INT_MIN) & (_lsr(keys[q] - kmin, sh) == Rv)
                        if mem3:
                            pp = I(fx.atomic_add(fx.add_offset(smem.ctl.ptr, I(2)), I(1), syncscope="workgroup"))
                            _sts(smem.tmp, pp, keys[q])
                    fx.gpu.barrier()
                    if tx < pop:
                        mine = I(smem.tmp.ptr[tx])
                        gcnt = I(0)
                        ecnt = I(0)
                        for qq, sq in range(0, pop, 1, init=[gcnt, ecnt]):
                            tq = I(smem.tmp.ptr[I(qq)])
                            rq = yield [sq[0] + (tq > mine).select(I(1), I(0)), sq[1] + (tq == mine).select(I(1), I(0))]
                        gq = rq[0]
                        eq_ = rq[1]
                        if (gq < need_r) & (need_r <= gq + eq_):
                            _sts(smem.ctl, 3, mine)
                            _sts(smem.ctl, 4, need_r - gq)
                            _sts(smem.ctl, 5, eq_)
                    fx.gpu.barrier()
                    return _uniform(smem.ctl.ptr[3]), _uniform(smem.ctl.ptr[4]), _uniform(smem.ctl.ptr[5])

                sh0 = fx.max(bl - 12, I(0))
                b0, a0, p0 = do_round(sh0, bl, I(0), need0, True)
                n0 = need0 - a0
                fin = I(0)
                if (sh0 == 0) | (p0 <= POPMAX):
                    if sh0 == 0:
                        kt = kmin + b0
                        need_eq = n0
                    else:
                        kt, need_eq, _ = brute(b0, sh0, n0, p0)
                    fin = I(1)
                if fin == 0:
                    sh1 = fx.max(sh0 - 12, I(0))
                    b1, a1, p1 = do_round(sh1, sh0, b0, n0, False)
                    r1 = (b0 << (sh0 - sh1)) + b1
                    n1 = n0 - a1
                    if (sh1 == 0) | (p1 <= POPMAX):
                        if sh1 == 0:
                            kt = kmin + r1
                            need_eq = n1
                        else:
                            kt, need_eq, _ = brute(r1, sh1, n1, p1)
                        fin = I(1)
                    if fin == 0:
                        b2, a2, _ = do_round(I(0), sh1, r1, n1, False)
                        kt = kmin + ((r1 << sh1) + b2)
                        need_eq = n1 - a2
            if all_sel:
                for q in range_constexpr(PER):
                    jq = q * NT + tx
                    buffer_ops.buffer_store(idxs[q], out_r, jq, mask=jq < N)
            else:
                mgs, mes = [], []
                for q in range_constexpr(PER):
                    mg = _ballot(keys[q] > kt)
                    me = _ballot(keys[q] == kt)
                    mgs.append(mg)
                    mes.append(me)
                    _sts(smem.wc, q * NW + wave, _popc(mg) + (_popc(me) << 16))
                fx.gpu.barrier()
                nflat = PER * NW
                incl_c = []
                carry = I(0)
                for ch in range_constexpr((nflat + 63) // 64):
                    vch = I(smem.wc.ptr[lane + 64 * ch])
                    ich = _wave_scan(vch, "add") + carry
                    incl_c.append(ich)
                    carry = _readlane(ich, 63)
                for q in range_constexpr(PER):
                    f = q * NW + wave
                    fm1 = fx.max(f - 1, I(0))
                    pfx = _readlane(incl_c[0], fx.min(fm1, I(63)))
                    for ch in range_constexpr(1, len(incl_c)):
                        lane_ch = fx.min(fx.max(fm1 - 64 * ch, I(0)), I(63))
                        pfx = (fm1 >= 64 * ch).select(_readlane(incl_c[ch], lane_ch), pfx)
                    pk = (f == 0).select(I(0), pfx)
                    gb = (pk & 0xFFFF) + _lane_prefix(mgs[q])
                    eb = ((pk >> 16) & 0xFFFF) + _lane_prefix(mes[q])
                    is_gt = keys[q] > kt
                    is_eq = keys[q] == kt
                    pos6 = gb + fx.min(eb, need_eq)
                    selv = is_gt | (is_eq & (eb < need_eq))
                    buffer_ops.buffer_store(idxs[q], out_r, pos6, mask=selv)
            for i7 in range_constexpr(K // NT + 1):
                p7 = need0 + tx + NT * i7
                buffer_ops.buffer_store(I(-1), out_r, p7, mask=p7 < K)
        else:
            VF = 4
            CHF = NCH * VF

            def load_f(ci, ok):
                return [buffer_ops.buffer_load(rsrc, ks_al + ci * CHF + (v * NT + tx) * 4, vec_width=4, dtype=F,
                                               cache_modifier=2, mask=ok) for v in range_constexpr(VF)]

            def keys_of(vec, ci, v):
                e0 = ks_al + ci * CHF + (v * NT + tx) * 4
                out = []
                for k in range_constexpr(4):
                    e = e0 + k
                    ok = (e >= ks) & (e < ke)
                    out.append(ok.select(_float_to_key(fx.Vector(vec)[k]), I(INT_MIN)))
                return e0, out

            def block_scan(v):
                incl = _wave_scan(v, "add")
                if lane == 63:
                    _sts(smem.wsum, wave, incl)
                fx.gpu.barrier()
                prior = I(0)
                total = I(0)
                for w in range_constexpr(NW):
                    wv = I(smem.wsum.ptr[w])
                    prior = prior + (wave > w).select(wv, I(0))
                    total = total + wv
                fx.gpu.barrier()
                return incl - v + prior, total

            nch = (ke - ks_al + (CHF - 1)) // CHF
            need = I(K)
            ds = []
            pref = I(0)
            for rnd in range_constexpr(3):
                _zero_hist(smem, tx, NT)
                fx.gpu.barrier()
                for ci, st in range(0, nch, 1, init=load_f(I(0), nch > 0)):
                    nxt = load_f(I(ci) + 1, (I(ci) + 1) < nch)
                    for v in range_constexpr(VF):
                        e0, kk = keys_of(st[v], I(ci), v)
                        for key in kk:
                            u = key ^ I(INT_MIN)
                            valid = key != I(INT_MIN)
                            if fx.const_expr(rnd == 0):
                                idx = valid.select(_lsr(u, 20), I(NBIN) + lane)
                            elif fx.const_expr(rnd == 1):
                                idx = (valid & (_lsr(u, 20) == ds[0])).select(_lsr(u, 8) & 0xFFF, I(NBIN) + lane)
                            else:
                                idx = (valid & (_lsr(u, 8) == pref)).select(u & 0xFF, I(NBIN) + lane)
                            hist_add1(idx)
                    yield [nxt[v] for v in range_constexpr(VF)]
                fx.gpu.barrier()
                d, above, _ = scan_hist_(need)
                fx.gpu.barrier()
                need = need - above
                ds.append(d)
                if fx.const_expr(rnd == 1):
                    pref = (ds[0] << 12) | d
            kt = ((ds[0] << 20) | (ds[1] << 8) | ds[2]) ^ I(INT_MIN)
            need_eq = need
            for ci, state in range(0, nch, 1, init=[I(0), I(0)] + load_f(I(0), nch > 0)):
                sr = state[0]
                er = state[1]
                nxt = load_f(I(ci) + 1, (I(ci) + 1) < nch)
                for v in range_constexpr(VF):
                    e0, kk = keys_of(state[2 + v], I(ci), v)
                    eqs = [kk[k] == kt for k in range_constexpr(4)]
                    gts = [kk[k] > kt for k in range_constexpr(4)]
                    ce = (eqs[0].select(I(1), I(0)) + eqs[1].select(I(1), I(0)) + eqs[2].select(I(1), I(0))
                          + eqs[3].select(I(1), I(0)))
                    pe, te = block_scan(ce)
                    sels = []
                    run_e = er + pe
                    for k in range_constexpr(4):
                        sels.append(gts[k] | (eqs[k] & (run_e < need_eq)))
                        run_e = run_e + eqs[k].select(I(1), I(0))
                    cs4 = (sels[0].select(I(1), I(0)) + sels[1].select(I(1), I(0)) + sels[2].select(I(1), I(0))
                           + sels[3].select(I(1), I(0)))
                    ps, ts = block_scan(cs4)
                    run_s = sr + ps
                    for k in range_constexpr(4):
                        buffer_ops.buffer_store(e0 + k - ks, out_r, run_s, mask=sels[k] & (run_s < K))
                        run_s = run_s + sels[k].select(I(1), I(0))
                    sr = sr + ts
                    er = er + te
                resf = yield [sr, er] + [nxt[v] for v in range_constexpr(VF)]
            for i in range_constexpr(K // NT + 1):
                p = resf[0] + tx + NT * i
                buffer_ops.buffer_store(I(-1), out_r, p, mask=p < K)

    @flyc.jit
    def launch(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_out: fx.Int64, i64_stride: fx.Int64,
               i32_out_stride: fx.Int32, arg_order: fx.Int64, rows: fx.Int32, stream: fx.Stream):
        ktopk(arg_lg, arg_ks, arg_ke, arg_out, i64_stride, i32_out_stride, arg_order).launch(
            grid=(I64(rows), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch
