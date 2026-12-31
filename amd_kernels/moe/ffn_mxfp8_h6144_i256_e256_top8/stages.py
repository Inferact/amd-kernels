# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Portions adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at a526f0d (through
# amd_kernels/moe/layer_tail_k2_h7168_ranks8/experts.py: the route, the route table, the expert tasks), MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.
"""Stages of the FFN launch. A stage waits only through ``c["poll"]`` and hands over only through ``c["put"]`` /
``c["put_words"]``, so any kernel body with a tagged ``Mailbox`` can call it.

    slice     (TP) 48 tasks of 128 columns: attention all-reduce over peer memory, + residual, RMSNorm -> bf16 and
              MXFP8 rows; ``final`` later adds the MoE all-reduce to the same columns
    router    128 tasks: 16 gate rows x 768 K each, fp32 partials -> RPART
    quant     every CTA: x -> e4m3 codes and e8m0 in LDS
    route     a task a token: sum of the 8 partials, top-8, renormalization -> ROUTE
    ug        8 tasks a picked expert (32 gate + 32 up rows, all of K), silu(g) * u, bf16, MXFP8 -> INTER, ISC
    down      256 tasks, one a CTA: 24 output rows over every picked expert, weighted, summed -> out

A rank's shared expert has a routed expert's shape, so it is slot 0 of the table of picked experts, picked by every
token at rank 8 with weight 1: the same gate / up and down code runs it, on its own weight addresses.

MXFP8 operands: a lane of ``mfma_scale_f32_16x16x128_f8f6f4`` holds 32 bytes, K 16 b .. + 16 of both 64-K halves of a
128-K step for block b = lane / 16, and one e8m0, that of K 32 b .. + 32. AITER's shuffled weights and scales have
exactly this order, so they are read in place."""

import math

import flydsl.expr as fx
from amd_kernels.common import buffer_ops as bo
from amd_kernels.common.mono.mx import (
    clamp_fp8,
    code_ceil,
    mfma_scaled,
    rcp_pow2,
)
from amd_kernels.common.mono.ops import (
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    butterfly,
    fp8_pack4,
    hw_exp2,
    hw_rcp,
    hw_rsq,
    lanes_below,
    mfma_bf16,
    popcount,
    readlane,
    row_sum,
    rsrc,
    traced,
    uniform,
    unlikely,
)
from amd_kernels.common.mono.plan import THREADS, WAVES
from amd_kernels.common.mono.sync import Addr
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

H, E, TOPK, RI = 6144, 256, 8, 256
ROWS = 16
MAX_S = 16  # an MFMA's 16 columns are the tokens
LOG2E = 1.0 / math.log(2.0)
UNIT = 127  # the e8m0 of 1.0

R_PARTS = 8
R_TASKS = (E // ROWS) * R_PARTS  # 128
RK = H // R_PARTS  # 768: a 128-wide chunk for six waves
RCH = 128
XR = RK + 8  # bf16 a padded router row in LDS
UG_GROUPS = RI // 32  # 8
W13_STEPS = H // 128  # 48
UG_UNIT = 6  # 128-K steps whose weights are loaded together; a wave has two such units in flight
UG_UNITS = W13_STEPS // 2 // UG_UNIT  # 4 a wave (half of K)
W2_STEPS = RI // 128  # 2
DOWN_ROWS = H // 256  # 24 output rows a workgroup: a 16-row tile and half of another
DOWN_BATCH = 1  # a wave's experts whose w2 is in flight together
XQ = H // 4 + 4  # words a quantized x row: + 16 B, so 16 rows do not share LDS banks
XSC = H // 32  # 192 e8m0, a word each
IQ = RI // 4 + 4  # words an INTER row in LDS
PICKS = TOPK + 1  # a token's picks, the shared expert's last
SLICES = H // 128  # 48
TWO_HOP_ROWS = 12  # from this many rows the smaller traffic is worth a second hop
# copies of the squares, of the route: many CTAs re-reading one line queue behind each other, and hold up its writers
MSQ_COPIES = ROUTE_COPIES = 8
SLICE_LANES = 32  # threads a token: four columns each
PEER_REGIONS = ("ar", "final")
SUM_REGIONS = ("arsum", "outsum")  # (two hops) the settled words of ``ar`` and ``final``
REGIONS = ("rpart", "route", "routes", "inter", "isc", "msq", "xt", "xqt", "xst") + PEER_REGIONS + SUM_REGIONS
RED = WAVES * 64 * 4  # words of a tile's eight partial sums
W13_BYTES, W2_BYTES = 2 * RI * H, H * RI


def max_u(s):
    """Experts S rows can pick at most."""
    return min(E, s * TOPK)


def two_hop(s):
    """Builds whose all-reduces go through each slice's ``owner``."""
    return s >= TWO_HOP_ROWS


def region_pairs(s):
    """Each scratch region's (value, tag) pairs."""
    return {
        "rpart": R_PARTS * s * E,
        "route": s * 2 * TOPK,
        "routes": (ROUTE_COPIES - 1) * s * 2 * TOPK,  # the other copies
        "inter": s * PICKS * (RI // 4),
        "isc": s * PICKS * UG_GROUPS,
        "msq": MSQ_COPIES * s * SLICES,
        "xt": s * H // 2,
        "xqt": s * H // 4,
        "xst": s * XSC,
    }


def peer_pairs(s, tp):
    """The peer regions, [source rank][token][bf16 pair]. One copy: a rank pushes a launch's ``ar`` only after it ended
    the launch before, which took every rank's ``final``, sent after that rank had read all of its ``ar``; and it
    pushes ``final`` only after every rank's ``ar`` of this launch, sent after that rank had read the last ``final``.

    Two-hop builds send a partial's slice to its ``owner`` only, and the owner sends the settled words to every rank
    ([token][bf16 pair]): 2 / tp of the bytes a link for one more hop. The order above holds: a launch ends on a rank
    with every owner's ``outsum``, which took every rank's ``final``, sent after that rank had every owner's ``arsum``,
    sent after the owner had read its ``ar``; an owner sends ``arsum`` / ``outsum`` only after this launch's partial of
    the receiving rank, whose launch before had ended."""
    assert tp <= SLICES, tp  # every rank owns a slice
    sums = {k: s * H // 2 for k in SUM_REGIONS} if two_hop(s) else {}
    return {k: tp * s * H // 2 for k in PEER_REGIONS} | sums


def f32_of(w):
    return fx.Int32(w).bitcast(fx.Float32)


def i32_of(v):
    return v.bitcast(fx.Int32)


def _vec(ptr, n):
    return fx.Vector(fx.ptr_load(ptr, result_type=fx.Vector.make_type(n, fx.Int32)))


def _load4(r, i, cm=0):
    return fx.Vector(bo.buffer_load(r, i, vec_width=4, dtype=T.i32, cache_modifier=cm))


def _load1(ptr, i):
    return fx.Int32(bo.buffer_load(rsrc(ptr), i, vec_width=1, dtype=T.i32))


def _cat8(lo, hi):
    return fx.Vector.from_elements([lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32)


@traced
def gate(c, region, i):
    """One thread waits for pair ``i``, the workgroup behind it. A bulk wait that starts microseconds early re-reads all
    of its words in every workgroup until they land, and slows the hand-offs before it."""
    if c["tid"] == 0:
        c["poll"]([(c[region], i, 1)])
    gpu.barrier()


# ---------------------------------------------------------------- router
def router_loads(c, i):
    """Task i = row group * R_PARTS + K part: this wave's 128-wide chunk of 16 gate rows, a lane 64 contiguous bytes
    (waves past the six chunks load the last one and add zero)."""
    lane, wave = c["lane"], c["wave"]
    ch = fx.min(wave, RK // RCH - 1)
    row = i // R_PARTS * ROWS + lane % 16
    base = (row * H + i % R_PARTS * RK + ch * RCH + lane // 16 * 8) // 2
    return [_load4(rsrc(c["w_gate"]), base + 16 * q, CM_NT) for q in range(4)]


@traced
def router_rows(c, q0):
    """Columns q0 RK .. + RK of the plain rows ``x`` -> LDS ``xl``."""
    s, tid = c["S"], c["tid"]
    words = s * RK // 8
    for j in range_constexpr((words + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * j, words - 1)
        t, kk = e // (RK // 8), e % (RK // 8) * 8
        v = _load4(rsrc(c["x"]), (t * H + q0 * RK + kk) // 2)
        if tid + THREADS * j < words:
            fx.ptr_store(v, c["xl"] + (t * XR + kk) // 2)
    gpu.barrier()


@traced
def router_rows_polled(c, q0):
    """``router_rows`` from the slices' stream rows and squares: the task normalizes its own columns, so the router does
    not wait for the slices' own norm."""
    s, tid = c["S"], c["tid"]
    n = s * RK // 4
    ix = [fx.min(tid + THREADS * j, n - 1) for j in range(-(-n // THREADS))]
    wn = [_f4(_load2(c["post_norm"], q0 * (RK // 2) + v % (RK // 4) * 2)) for v in ix]
    t, i = fx.min(tid // SLICE_LANES, s - 1), tid % SLICE_LANES
    got = c["poll"]([(c["xt"], v // (RK // 4) * (H // 2) + q0 * (RK // 2) + v % (RK // 4) * 2, 2) for v in ix])
    inv = _rcp_rms(c, poll_msq(c, t, i), i)
    if (tid < s * SLICE_LANES) & (i == 0):
        fx.ptr_store(inv, c["red"] + t)
    gpu.barrier()
    for v, g, m in zip(ix, got, wn):
        at = c["xl"] + (v // (RK // 4) * (XR // 2) + v % (RK // 4) * 2)
        inv, h = fx.ptr_load(c["red"] + v // (RK // 4)), _f4(g)
        x = _pair_words([bf16_round(h[d] * inv * m[d]) for d in range(4)])
        fx.ptr_store(x[0], at)
        fx.ptr_store(x[1], at + 1)
    gpu.barrier()


@traced
def poll_msq(c, t, i):
    """Token t's squares from this CTA's copy, a pair for each of the first threads i of ``SLICE_LANES``."""
    a = b = fx.Int32(0)
    if (c["tid"] < c["S"] * SLICE_LANES) & (i < SLICES // 2):
        got = c["poll"]([(c["msq"], (fx.block_idx.x % MSQ_COPIES * c["S"] + t) * SLICES + i * 2, 2)])[0]
        a, b = got[0], got[1]
    return [a, b]


def _rcp_rms(c, m, i):
    """1 / rms of a token's row from its slices' squares ``m`` (``poll_msq``), the same bits wherever it is computed."""
    ms = butterfly((i < SLICES // 2).select(f32_of(m[0]) + f32_of(m[1]), fx.Float32(0.0)), (16, 8, 4, 2, 1))
    return hw_rsq(ms * fx.Float32(1.0 / H) + fx.Float32(c["eps"]))


@traced
def stage_router(c, i, ops):
    """The task's x columns -> LDS, the MFMAs, the eight waves' sum in wave order -> RPART[part][token][expert]."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    q0 = i % R_PARTS
    if const_expr(c["tp"] > 1):
        router_rows_polled(c, q0)
    else:
        router_rows(c, q0)
    c["mark"](16)
    live = wave < RK // RCH
    kk = fx.min(wave, RK // RCH - 1) * RCH + lane // 16 * 8
    t = fx.min(lane % 16, s - 1)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for q in range_constexpr(4):
        xb = _vec(c["xl"] + (t * XR + kk + 32 * q) // 2, 4)
        xb = fx.Vector.from_elements([live.select(xb[d], fx.Int32(0)) for d in range(4)], fx.Int32)
        acc = mfma_bf16(ops[q].bitcast(fx.BFloat16), xb.bitcast(fx.BFloat16), acc)
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    c["mark"](17)
    if tid < s * (ROWS // 2):
        t, r = tid // (ROWS // 2), tid % (ROWS // 2) * 2
        vals = [i32_of(row_sum(red, r + d, t)) for d in range(2)]
        c["put_words"](c["rpart"], (q0 * s + t) * E + i // R_PARTS * ROWS + r, vals)
    gpu.barrier()


@traced
def route_parts(c, t):
    """Token t's partials -> LDS ``vals[part][expert]``, wave q part q."""
    lane, wave, s = c["lane"], c["wave"], c["S"]
    at = (wave * s + t) * E + 4 * lane
    # before the wait, not after it: a round trip less
    c["bias_v"] = [f32_of(_load1(c["bias"], lane + 64 * i)) for i in range(E // 64)]
    got = c["poll"]([(c["rpart"], at, 2), (c["rpart"], at + 2, 2)])
    for d in range_constexpr(4):
        fx.ptr_store(f32_of(got[d // 2][d % 2]), c["vals"] + (wave * E + 4 * lane + d))
    gpu.barrier()


def _okey(v):
    """An order-preserving uint32 key of an f32 (larger float, larger key)."""
    b = i32_of(v)
    return fx.Uint32((b < fx.Int32(0)).select(~b, b ^ fx.Int32(-2147483648)))


@traced
def _route_out(c, t, sel, rank, me, ms):
    """The picks' sigmoids in rank order, summed serially -> ROUTE (expert, sigmoid * (scale / sum)) at the rank."""
    red = c["red"]
    if sel:
        fx.ptr_store(ms, red + (192 + rank))
    total = fx.ptr_load(red + 192)
    for j in range_constexpr(1, TOPK):
        total = total + fx.ptr_load(red + (192 + j))
    mul = fx.Float32(c["route_scale"]) / total
    if sel:
        at = t * 2 * TOPK + rank
        me = fx.min(fx.max(me, 0), fx.Int32(E - 1))
        c["put"](c["route"], at, me)
        c["put"](c["route"], at + TOPK, ms * mul)
        for q in range_constexpr(ROUTE_COPIES - 1):
            c["put"](c["routes"], q * c["S"] * 2 * TOPK + at, me)
            c["put"](c["routes"], q * c["S"] * 2 * TOPK + at + TOPK, ms * mul)


@traced
def stage_route(c, t):
    """Token t (wave 0, experts lane + 64 i): logits = the parts in part order, sigmoid + bias, the top 8 by (choice
    descending, lower expert first). The least of eight disjoint groups' maxima bounds the 8th largest choice from
    below: the choices at or above it (about 17 for choices in random order) are compacted and each ranked against the
    others. More than 64 candidates cannot be ranked so (a warm-up's NaN row): the exact 8th choice by a bit search
    first."""
    lane, wave, red, bias = c["lane"], c["wave"], c["red"], c["bias_v"]
    if wave == 0:
        per = E // 64
        keys, sigs = [], []
        for i in range_constexpr(per):
            lg = fx.ptr_load(c["vals"] + (lane + 64 * i))
            for q in range_constexpr(1, R_PARTS):
                lg = lg + fx.ptr_load(c["vals"] + (q * E + lane + 64 * i))
            sg = hw_rcp(fx.Float32(1.0) + hw_exp2(lg * fx.Float32(-LOG2E)))
            sc = sg + bias[i]
            keys.append(_okey((sc == sc).select(sc, fx.Float32(-3.0e38))))  # NaN ranks last
            sigs.append((sg == sg).select(sg, fx.Float32(0.0)))

        def count_ge(th):
            n = fx.Int32(0)
            for i in range_constexpr(per):
                n = n + popcount(ballot(keys[i] >= th))
            return n

        lm = keys[0]
        for i in range_constexpr(1, per):
            lm = (keys[i] > lm).select(keys[i], lm)
        # eight groups of 8 lanes: each has a choice at or above the least of the groups' maxima
        flip = fx.Int32(-2147483648)  # as signed words: the lane swaps return Int32
        lm = butterfly(butterfly(fx.Int32(lm) ^ flip, (4, 2, 1), fx.max), (32, 16, 8), fx.min)
        th = fx.Uint32(uniform(lm) ^ flip)
        n_c = count_ge(th)
        if unlikely(n_c > 64):
            # ties at the 8th choice: only the lowest experts among them can win
            t1 = fx.Uint32(0)
            for bit in range_constexpr(31, -1, -1):
                cand = t1 | fx.Uint32(1 << bit)
                t1 = (count_ge(cand) >= TOPK).select(cand, t1)
            n_gt = fx.Int32(0)
            for i in range_constexpr(per):
                n_gt = n_gt + popcount(ballot(keys[i] > t1))
            eq_before = fx.Int32(0)
            pos0 = fx.Int32(0)
            for i in range_constexpr(per):
                eqb = ballot(keys[i] == t1)
                sel = (keys[i] > t1) | ((keys[i] == t1) & (eq_before + lanes_below(eqb, lane) < TOPK - n_gt))
                selb = ballot(sel)
                if sel:
                    pos = pos0 + lanes_below(selb, lane)
                    fx.ptr_store(f32_of(fx.Int32(keys[i])), red + pos)
                    fx.ptr_store(f32_of(lane + 64 * i), red + (64 + pos))
                    fx.ptr_store(sigs[i], red + (128 + pos))
                eq_before = eq_before + popcount(eqb)
                pos0 = pos0 + popcount(selb)
            n_c = fx.Int32(TOPK)
        else:
            pos0 = fx.Int32(0)
            for i in range_constexpr(per):
                cb = ballot(keys[i] >= th)
                if keys[i] >= th:
                    pos = pos0 + lanes_below(cb, lane)
                    fx.ptr_store(f32_of(fx.Int32(keys[i])), red + pos)
                    fx.ptr_store(f32_of(lane + 64 * i), red + (64 + pos))
                    fx.ptr_store(sigs[i], red + (128 + pos))
                pos0 = pos0 + popcount(cb)
        q = fx.min(lane, n_c - 1)
        mki = i32_of(fx.ptr_load(red + q))
        mk = fx.Uint32(mki)
        me = i32_of(fx.ptr_load(red + (64 + q)))
        ms = fx.ptr_load(red + (128 + q))
        rank = fx.Int32(0)
        nc = uniform(n_c)
        j0 = fx.Int32(0)
        while j0 < nc:
            for u in range_constexpr(8):
                ok, oe = fx.Uint32(readlane(mki, j0 + u)), readlane(me, j0 + u)
                before = ((ok > mk) | ((ok == mk) & (oe < me))) & (j0 + u < nc)
                rank = rank + before.select(fx.Int32(1), fx.Int32(0))
            j0 = uniform(j0 + 8)
        _route_out(c, t, (lane < nc) & (rank < TOPK), rank, me, ms)
    gpu.barrier()


# ---------------------------------------------------------------- all-reduces, norm
def _slice_item(c, j):
    """(token, column / 4 in the slice, live, bf16-pair index in a row) of this thread."""
    t, i = fx.min(c["tid"] // SLICE_LANES, c["S"] - 1), c["tid"] % SLICE_LANES
    return t, i, c["tid"] < c["S"] * SLICE_LANES, j * 64 + 2 * i


def _load2(ptr, i):
    return fx.Vector(bo.buffer_load(rsrc(ptr), i, vec_width=2, dtype=T.i32))


def _f4(w):
    """Two bf16-pair words -> four f32."""
    return [f32_of(w[d // 2] << 16) if d % 2 == 0 else f32_of(w[d // 2] & fx.Int32(-65536)) for d in range(4)]


@traced
def _live_sum(c, region, t, pair, live):
    """``_peer_sum`` in the live threads, 0 in the others: those would re-read the last token's words all the while."""
    a0 = a1 = a2 = a3 = fx.Float32(0.0)
    if live:
        v = _peer_sum(c, region, t, pair)
        a0, a1, a2, a3 = v[0], v[1], v[2], v[3]
    return [a0, a1, a2, a3]


def _peer_sum(c, region, t, pair):
    """Four columns of every rank's partial, summed in rank order (the same words and order on every rank)."""
    got = c["poll"]([(c[region], (p * c["S"] + t) * (H // 2) + pair, 2) for p in range(c["tp"])])
    tot = _f4(got[0])
    for p in range_constexpr(1, c["tp"]):
        v = _f4(got[p])
        tot = [tot[d] + v[d] for d in range(4)]
    return tot


def _pair_words(v):
    return [i32_of(bf16_pair(v[0], v[1])), i32_of(bf16_pair(v[2], v[3]))]


def owner(c, pair):
    """(two hops) The rank that adds the partials of the slice of bf16 pair ``pair``."""
    return pair // 64 % c["tp"]


@traced
def push(c, peers, t, pair, words):
    """Two bf16-pair words of this rank's partial -> every rank's region (``peers``); two hops: the slice's owner's."""
    for p in range_constexpr(c["tp"]):
        if const_expr(two_hop(c["S"])):
            if owner(c, pair) == p:
                c["put_words"](peers[p], (c["rank"] * c["S"] + t) * (H // 2) + pair, words)
        else:
            c["put_words"](peers[p], (c["rank"] * c["S"] + t) * (H // 2) + pair, words)


@traced
def settle(c, region, sums, peers, t, pair, live, base):
    """(two hops) ``base`` + the ranks' summed partials as two bf16-pair words: the slice's owner adds and sends them to
    every rank's ``sums`` (``peers``)."""
    if live & (owner(c, pair) == c["rank"]):
        tot = _peer_sum(c, region, t, pair)
        words = _pair_words([base[d] + tot[d] for d in range(4)])
        for p in range_constexpr(c["tp"]):
            c["put_words"](peers[p], t * (H // 2) + pair, words)
    a = b = fx.Int32(0)
    if live:
        got = c["poll"]([(c[sums], t * (H // 2) + pair, 2)])[0]
        a, b = got[0], got[1]
    return [a, b]


@traced
def stage_slice(c, j, peers, sums):
    """Columns 128 j ..: h = bf16(residual + sum of the ranks' attention partials) -> XT, and kept in LDS for
    ``stage_final``; x = bf16(h * weight / rms(h)), its MXFP8 -> XQT, XST. The squares meet through MSQ, a word a
    slice."""
    s = c["S"]
    t, i, live, pair = _slice_item(c, j)
    part = _load2(c["x"], t * (H // 2) + pair)
    res = _f4(_load2(c["residual"], t * (H // 2) + pair))
    wn = _f4(_load2(c["post_norm"], pair))
    if live:
        push(c, peers, t, pair, [part[0], part[1]])
    c["mark"](13)
    if const_expr(two_hop(c["S"])):
        h = _f4(settle(c, "ar", "arsum", sums, t, pair, live, res))
    else:
        tot = _live_sum(c, "ar", t, pair, live)
        h = [bf16_round(res[d] + tot[d]) for d in range(4)]
    c["mark"](14)
    sq = butterfly(h[0] * h[0] + h[1] * h[1] + h[2] * h[2] + h[3] * h[3], (16, 8, 4, 2, 1))
    if live:
        for d in range_constexpr(4):
            fx.ptr_store(h[d], c["hl"] + (t * 128 + 4 * i + d))
        if i == 0:
            for q in range_constexpr(MSQ_COPIES):
                c["put"](c["msq"], (q * s + t) * SLICES + j, sq)
        c["put_words"](c["xt"], t * (H // 2) + pair, _pair_words(h))
    inv = _rcp_rms(c, poll_msq(c, t, i), i)
    c["mark"](15)
    x = [bf16_round(h[d] * inv * wn[d]) for d in range(4)]
    amax = fx.max(fx.max(abs(x[0]), abs(x[1])), fx.max(abs(x[2]), abs(x[3])))
    code = code_ceil(butterfly(amax, (4, 2, 1), fx.max) * fx.Float32(1.0 / 448.0))
    r = rcp_pow2(code)
    if live:
        c["put_words"](c["xqt"], t * (H // 4) + j * 32 + i, [fp8_pack4(*[clamp_fp8(v * r) for v in x])])
        if i % 8 == 0:
            c["put"](c["xst"], t * XSC + j * 4 + i // 8, code)
    gpu.barrier()


@traced
def stage_final(c, j):
    """Columns 128 j ..: bf16(h + sum of the ranks' MoE partials) -> ``out`` (h from this CTA's ``stage_slice``)."""
    t, i, live, pair = _slice_item(c, j)
    if const_expr(two_hop(c["S"])):
        h = [fx.ptr_load(c["hl"] + (t * 128 + 4 * i + d)) for d in range(4)]
        got = settle(c, "final", "outsum", c["outsum_peer"], t, pair, live, h)
        if live:
            bo.buffer_store(fx.Vector.from_elements([got[0], got[1]], fx.Int32), rsrc(c["out"]), t * (H // 2) + pair)
    else:
        tot = _live_sum(c, "final", t, pair, live)
        if live:
            v = [fx.ptr_load(c["hl"] + (t * 128 + 4 * i + d)) + tot[d] for d in range(4)]
            w = fx.Vector.from_elements(_pair_words(v), fx.Int32)
            bo.buffer_store(w, rsrc(c["out"]), t * (H // 2) + pair)
    gpu.barrier()


@traced
def load_quant(c):
    """The slices' MXFP8 rows and their e8m0 -> LDS, as ``stage_quant`` lays them out."""
    s, tid = c["S"], c["tid"]
    n, ns = s * (H // 8), s * (XSC // 2)
    ix = [fx.min(tid + THREADS * j, n - 1) for j in range(-(-n // THREADS))]
    iy = [fx.min(tid + THREADS * j, ns - 1) for j in range(-(-ns // THREADS))]
    gate(c, "xst", (s - 1) * XSC + fx.block_idx.x % SLICES * 4)
    got = c["poll"]([(c["xst"], v * 2, 2) for v in iy] + [(c["xqt"], v * 2, 2) for v in ix])
    for v, g in zip(iy, got):
        fx.ptr_store(g[0], c["xs"] + v * 2)
        fx.ptr_store(g[1], c["xs"] + (v * 2 + 1))
    for v, g in zip(ix, got[len(iy):]):
        at = c["xq"] + (v // (H // 8) * XQ + v % (H // 8) * 2)
        fx.ptr_store(g[0], at)
        fx.ptr_store(g[1], at + 1)
    gpu.barrier()


# ---------------------------------------------------------------- activation quant, route table
@traced
def stage_quant(c):
    """x -> LDS: e4m3 codes (rows of XQ words) and e8m0 (XSC words a row). Four lanes hold a 32-column block."""
    s, tid = c["S"], c["tid"]
    n = s * (H // 8)
    rounds = -(-n // THREADS)
    for j0 in range_constexpr(0, rounds, 6):
        idx = [tid + THREADS * j for j in range(j0, min(j0 + 6, rounds))]
        got = [_load4(rsrc(c["x"]), fx.min(v, n - 1) * 4) for v in idx]
        for v, w in zip(idx, got):
            if v < n:
                vals = []
                for d in range_constexpr(4):
                    vals += [f32_of(w[d] << 16), f32_of(w[d] & fx.Int32(-65536))]
                amax = abs(vals[0])
                for d in range_constexpr(1, 8):
                    amax = fx.max(amax, abs(vals[d]))
                amax = butterfly(amax, (2, 1), fx.max)
                code = code_ceil(amax * fx.Float32(1.0 / 448.0))
                r = rcp_pow2(code)
                qv = [clamp_fp8(a * r) for a in vals]
                t, k8 = v // (H // 8), v % (H // 8)
                pk = fx.Vector.from_elements([fp8_pack4(*qv[:4]), fp8_pack4(*qv[4:])], fx.Int32)
                fx.ptr_store(pk, c["xq"] + (t * XQ + k8 * 2))
                if k8 % 4 == 0:
                    fx.ptr_store(code, c["xs"] + (t * XSC + k8 // 4))
    gpu.barrier()


@traced
def init_shared(c):
    """Slot 0 of the route table: the shared expert (id E), picked by every token at rank TOPK."""
    if c["tid"] == 0:
        fx.ptr_store(fx.Int32(E), c["expert"] + 0)
    if c["tid"] < c["S"]:
        fx.ptr_store(fx.Int32(TOPK), c["kof"] + c["tid"])
    gpu.barrier()


@traced
def load_route(c):
    """ROUTE -> LDS (``route``: ids, weights), then U, the picked experts in ascending order, after the shared expert's
    slot if there is one: ``expert[slot]`` and ``kof[slot][t]``, the rank at which token t picked the slot's expert
    (-1: it did not). Returns the slots' count."""
    s, tid, lane, wave, sh = c["S"], c["tid"], c["lane"], c["wave"], c["shared"]
    n, npk, nk = s * 2 * TOPK, s * TOPK, max_u(s) * s
    assert n <= THREADS and E <= THREADS
    if tid < n // 2:
        q = fx.block_idx.x % ROUTE_COPIES  # copy 0 lies in ``route``, the others follow each other in ``routes``
        a = (q == 0).select(c["route"].value, c["routes"].value + fx.Int64((q - 1) * (n * 8)))
        got = c["poll"]([(Addr("route", c["route"].space, a), 2 * tid, 2)])
        fx.ptr_store(got[0][0], c["route_l"] + 2 * tid)
        fx.ptr_store(got[0][1], c["route_l"] + (2 * tid + 1))
    if tid < E:
        fx.ptr_store(fx.Int32(0), c["eslot"] + tid)
    for i in range_constexpr((nk + THREADS - 1) // THREADS):
        if tid + THREADS * i < nk:
            fx.ptr_store(fx.Int32(-1), c["kof"] + (sh * s + tid + THREADS * i))
    gpu.barrier()
    c["mark"](18)
    j = fx.min(tid, npk - 1)
    # after a failed wait the words are garbage: the clamp keeps every address in range
    e = fx.max(fx.min(fx.ptr_load(c["route_l"] + (j // TOPK * 2 * TOPK + j % TOPK)), E - 1), 0)
    if tid < npk:
        fx.ptr_store(fx.Int32(1), c["eslot"] + e)
    gpu.barrier()
    # each wave holds the picked experts as four masks: a slot is a count of bits, no scan through LDS
    at, tot = fx.Int32(sh), fx.Int32(sh)
    for i in range_constexpr(E // 64):
        hit = fx.ptr_load(c["eslot"] + (lane + 64 * i)) != 0
        m = ballot(hit)
        if hit & (wave == 0):
            fx.ptr_store(lane + 64 * i, c["expert"] + (tot + lanes_below(m, lane)))
        at = at + (e // 64 > i).select(popcount(m), (e // 64 == i).select(lanes_below(m, e % 64), fx.Int32(0)))
        tot = tot + popcount(m)
    if tid < npk:
        fx.ptr_store(tid % TOPK, c["kof"] + (at * s + tid // TOPK))
    gpu.barrier()
    return uniform(tot)


# ---------------------------------------------------------------- gate / up
def expert_at(c, slot, which):
    """(the id within its tensor, weight address, scale address) of slot ``slot``'s ``which`` ("w13" / "w2")."""
    e = uniform(fx.ptr_load(c["expert"] + slot))
    if const_expr(not c["shared"]):
        return e, c[which], c[which + "s"]
    sh = e == E
    return (sh.select(fx.Int32(0), e), sh.select(c["sh" + which], c[which]),
            sh.select(c["sh" + which + "s"], c[which + "s"]))


def ug_loads(c, task, total, u):
    """Unit u of ug task ``task`` for this wave: UG_UNIT 128-K steps of its 16 rows and their scale words. A task past
    ``total`` reads one cached tile over and over: no memory traffic."""
    lane, wave = c["lane"], c["wave"]
    live = task < total
    tk = live.select(task, fx.Int32(0))
    e, wp, sp = expert_at(c, tk // UG_GROUPS, "w13")
    rg = tk % UG_GROUPS * 2 + wave % 2
    gu = wave % 4 // 2
    s0 = wave // 4 * (W13_STEPS // 2) + u * UG_UNIT
    base = e * (W13_BYTES // 4) + (rg * 2 + gu) * (W13_STEPS * 512) + lane * 4
    r_w = rsrc(wp)
    out = []
    for i in range(UG_UNIT):
        at = live.select(base + (s0 + i) * 512, lane * 4)
        out.append(_cat8(_load4(r_w, at, CM_NT), _load4(r_w, at + 256, CM_NT)))
    sbase = e * (2 * RI * (H // 32) // 4) + (rg * (W13_STEPS // 2) + s0 // 2) * 64 + lane
    out += [_load1(sp, live.select(sbase + i * 64, lane)) for i in range(UG_UNIT // 2)]
    return out


def ug_unit(c, u, ops, acc):
    """The unit's MFMAs against every token's quantized x (lane % 16 the token)."""
    s, lane, wave = c["S"], c["lane"], c["wave"]
    t, kb = fx.min(lane % 16, s - 1), lane // 16
    gu = wave % 4 // 2
    s0 = wave // 4 * (W13_STEPS // 2) + u * UG_UNIT
    for i in range_constexpr(UG_UNIT):
        at = c["xq"] + (t * XQ + (s0 + i) * 32 + kb * 4)
        sb = fx.ptr_load(c["xs"] + (t * XSC + (s0 + i) * 4 + kb))
        sa = (ops[UG_UNIT + i // 2] >> (gu * 8 + i % 2 * 16)) & 0xFF
        acc = mfma_scaled(ops[i], _cat8(_vec(at, 4), _vec(at + 16, 4)), acc, sa, sb)
    return acc


@traced
def ug_out(c, task, acc):
    """g and u summed over the K halves; h = bf16(silu(g) u) of token tid / 32, column 32 g + tid % 32; MXFP8 -> INTER
    and ISC of the tokens that picked the expert (pick = k S + t)."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    slot, g = task // UG_GROUPS, task % UG_GROUPS
    fx.ptr_store(acc, red + (wave * 64 + lane) * 4)
    gpu.barrier()
    col = tid % 32
    tt = fx.min(tid // 32, s - 1)
    k = fx.ptr_load(c["kof"] + (slot * s + tt))
    live = (tid // 32 < s) & (k >= 0)
    r, w0 = col % 16, col // 16
    at = red + ((w0 * 64 + 16 * (r // 4) + tt) * 4 + r % 4)
    gv = fx.ptr_load(at) + fx.ptr_load(at + 4 * 256)
    uv = fx.ptr_load(at + 2 * 256) + fx.ptr_load(at + 6 * 256)
    sg = hw_rcp(fx.Float32(1.0) + hw_exp2(gv * fx.Float32(-LOG2E)))
    v = bf16_round(gv * sg * uv)
    code = code_ceil(butterfly(abs(v), (16, 8, 4, 2, 1), fx.max) * fx.Float32(1.0 / 448.0))
    q = clamp_fp8(v * rcp_pow2(code))
    gpu.barrier()
    fx.ptr_store(q, red + tid)
    gpu.barrier()
    if live & (col < 4):
        base = red + (tt * 32 + col * 8)
        w = [fp8_pack4(*[fx.ptr_load(base + (4 * h + j)) for j in range(4)]) for h in range(2)]
        pick = k * s + tt
        c["put_words"](c["inter"], pick * (RI // 4) + g * 8 + col * 2, w)
        if col == 0:
            c["put"](c["isc"], pick * UG_GROUPS + g, code)
    gpu.barrier()


@traced
def run_ug(c, task, total, step):
    """Tasks ``task``, + ``step``, .. below ``total``, a unit's weights loaded while the unit before is multiplied."""
    ops = ug_loads(c, task, total, 0)
    while task < total:
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        for u in range_constexpr(UG_UNITS):
            last = u == UG_UNITS - 1
            nxt = ug_loads(c, task + step if last else task, total, 0 if last else u + 1)
            acc = ug_unit(c, u, ops, acc)
            ops = nxt
        ug_out(c, task, acc)
        task = task + step


# ---------------------------------------------------------------- down
@traced
def load_inter(c):
    """Every pick's INTER words and ISC codes -> LDS, in one poll batch."""
    s, tid = c["S"], c["tid"]
    picks = s * (TOPK + c["shared"])
    n, nc = picks * (RI // 4) // 2, picks * UG_GROUPS // 2
    per, perc = -(-n // THREADS), -(-nc // THREADS)
    ix = [fx.min(tid + THREADS * i, n - 1) * 2 for i in range(per)]
    ic = [fx.min(tid + THREADS * i, nc - 1) * 2 for i in range(perc)]
    got = c["poll"]([(c["inter"], i, 2) for i in ix] + [(c["isc"], i, 2) for i in ic])
    for j in range_constexpr(per):
        if tid + THREADS * j < n:
            at = c["interq"] + (ix[j] // (RI // 4) * IQ + ix[j] % (RI // 4))
            fx.ptr_store(got[j][0], at)
            fx.ptr_store(got[j][1], at + 1)
    for j in range_constexpr(perc):
        if tid + THREADS * j < nc:
            fx.ptr_store(got[per + j][0], c["intsc"] + ic[j])
            fx.ptr_store(got[per + j][1], c["intsc"] + (ic[j] + 1))
    gpu.barrier()


def down_tiles(c, bid):
    """The two 16-row tiles that hold rows 24 bid .., and for each whether this lane's row is one of them."""
    r0 = bid * DOWN_ROWS
    out = []
    for p in range(2):
        rg = r0 // ROWS + p
        row = rg * ROWS + c["lane"] % 16
        out.append((rg, (row >= r0) & (row < r0 + DOWN_ROWS)))
    return out


def down_loads(c, bid, nt, b0):
    """This lane's rows of the w2 tiles, and the scale words, of this wave's experts b0, b0 + 8, .. (cached bytes for the
    experts past |U| and the tiles' other rows)."""
    lane = c["lane"]
    tiles, words = [], []
    for j in range(DOWN_BATCH):
        live = b0 + WAVES * j < nt
        e, wp, sp = expert_at(c, fx.min(b0 + WAVES * j, nt - 1), "w2")
        r_w = rsrc(wp)
        for rg, mine in down_tiles(c, bid):
            base = e * (W2_BYTES // 4) + rg * (W2_STEPS * 512) + lane * 4
            for st in range(W2_STEPS):
                at = (live & mine).select(base + st * 512, lane * 4)
                tiles.append(_cat8(_load4(r_w, at, CM_NT), _load4(r_w, at + 256, CM_NT)))
            words.append(_load1(sp, live.select((e * (H // 32) + rg // 2) * 64 + lane, lane)))
    return tiles + words


@traced
def stage_down(c, bid, nt, ops):
    """Output rows 24 bid ..: wave w the experts w, w + 8, .. of U (``ops``: its first batch), each token's product
    times its weight summed in registers, then the waves in wave order, one bf16 rounding -> ``out``, or (TP) every
    rank's FINAL."""
    s, tid, lane, wave, red = c["S"], c["tid"], c["lane"], c["wave"], c["red"]
    t, kb = fx.min(lane % 16, s - 1), lane // 16
    tot = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
    rgs = [rg for rg, _ in down_tiles(c, bid)]
    b0 = wave
    while b0 < nt:
        nb = b0 + WAVES * DOWN_BATCH
        nxt = down_loads(c, bid, nt, nb)
        for j in range_constexpr(DOWN_BATCH):
            slot = b0 + WAVES * j
            k = fx.ptr_load(c["kof"] + (fx.min(slot, nt - 1) * s + t))
            picked = (slot < nt) & (k >= 0)
            k = fx.max(k, 0)
            pick = k * s + t
            wt = f32_of(fx.ptr_load(c["route_l"] + (t * 2 * TOPK + TOPK + fx.min(k, TOPK - 1))))
            wt = (k == TOPK).select(fx.Float32(1.0), wt)  # the shared expert
            wt = picked.select(wt, fx.Float32(0.0))
            acc = [fx.Vector.filled(4, 0.0, fx.Float32) for _ in range(2)]
            for st in range_constexpr(W2_STEPS):
                at = c["interq"] + (pick * IQ + st * 32 + kb * 4)
                b = _cat8(_vec(at, 4), _vec(at + 16, 4))
                b = fx.Vector.from_elements([picked.select(b[d], fx.Int32(0)) for d in range(8)], fx.Int32)
                sb = picked.select(fx.ptr_load(c["intsc"] + (pick * UG_GROUPS + st * 4 + kb)), fx.Int32(UNIT))
                for p in range_constexpr(2):
                    q = j * 2 + p
                    sa = (ops[DOWN_BATCH * 2 * W2_STEPS + q] >> (rgs[p] % 2 * 8 + st * 16)) & 0xFF
                    acc[p] = mfma_scaled(ops[q * W2_STEPS + st], b, acc[p], sa, sb)
            tot = [fx.Vector.from_elements([tot[p][d] + acc[p][d] * wt for d in range(4)], fx.Float32) for p in range(2)]
        b0 = nb
        ops = nxt
    for p in range_constexpr(2):
        fx.ptr_store(tot[p], red + (p * RED + (wave * 64 + lane) * 4))
    gpu.barrier()
    c["mark"](19)
    n = DOWN_ROWS // 4
    if tid < s * n:
        tt, row = tid // n, bid * DOWN_ROWS + tid % n * 4
        base = red + (row // ROWS - rgs[0]) * RED
        v = [row_sum(base, row % ROWS + d, tt) for d in range(4)]
        if const_expr(c["tp"] > 1):
            push(c, c["final_peer"], tt, row // 2, _pair_words(v))
        else:
            w = fx.Vector.from_elements(_pair_words(v), fx.Int32)
            bo.buffer_store(w, rsrc(c["out"]), (tt * H + row) // 2)
    gpu.barrier()
