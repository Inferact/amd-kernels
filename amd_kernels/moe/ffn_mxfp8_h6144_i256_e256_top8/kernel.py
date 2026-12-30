# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The FFN launch: 256 workgroups x 512 threads, one a compute unit, all resident.

    CTAs 0 .. 47          (TP) a 128-column slice: attention all-reduce, residual, RMSNorm, MXFP8; at the end the MoE
                          all-reduce of the same columns
    CTAs 48 .. 175        router parts
    CTAs 176 .. 176+S-1   the route of token CTA - 176
    CTAs 192 .. 199       the shared expert's gate / up, while the route is pending
    every CTA             quantized rows, route table, gate / up (tasks from CTA 255 down, the shared expert's CTAs
                          last, + 256, ..), then down (24 output rows)

``Build.tp`` 1: from normalized rows to this rank's partial; > 1: from the attention's partial to the settled stream.
Hand-offs are (value, tag) pairs in scratch or peer memory, the tag a step epoch and the launch's slot, so nothing is
zeroed between launches. Every wait gives up after 10 s and sets the rank's sticky health word (``common/mono``); a TP
launch then sets every rank's before it ends."""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels import warm_up
from amd_kernels.common.mono.debug import region_ids, stamp, stamp_begin, stamp_flush
from amd_kernels.common.mono.abi import FAILED, PEER_HEAD
from amd_kernels.common.mono.ops import CM_SYS, ld_i32, lds_bytes, load_ptr64, rsrc, traced, uniform
from amd_kernels.common import buffer_ops as bo
from amd_kernels.common.mono.plan import (
    BLOCKS,
    HEALTH_WORDS,
    LDS_BYTES,
    THREADS,
    KernelAbi,
    key_tuple,
    pair_layout,
    source_digest,
)
from amd_kernels.common.mono.ranks import peer_bases
from amd_kernels.common.mono.sync import Mailbox, ld_health, preg, sreg, stall
from flydsl.expr import const_expr
from flydsl.expr.typing import Int32, Int64

from . import stages as st

_SOURCES = source_digest("common/mono", "moe/ffn_mxfp8_h6144_i256_e256_top8")
# timeline points: 0 start, 1 router parts pushed, 2 quant, 3 partials polled, 4 route pushed, 5 route table,
# 6 ug done, 7 INTER in LDS, 8 first down task, 9 down done, 10 slice done, 11 shared gate / up done, 12 final reduced,
# 13 partial sent, 14 attention sum, 15 squares, 16 router rows in LDS, 17 router product, 18 route words in LDS,
# 19 down product
TL_POINTS = 20
SLOTS = 256  # launches a step
R0, T0, SH0 = st.SLICES, 176, 192  # the router's, the routes' and the shared expert's first CTA
HEALTH_AT = PEER_HEAD  # a peer buffer: the ranks' flags, this rank's health words, the regions
PEER_AT = -(-(HEALTH_AT + 4 * HEALTH_WORDS) // 4096) * 4096
assert R0 + st.R_TASKS <= T0 and T0 + st.MAX_S <= SH0

ABI = KernelAbi((
    "x", "residual", "post_norm", "w_gate", "bias", "w13", "w13s", "w2", "w2s", "shw13", "shw13s", "shw2", "shw2s",
    "out", "scratch", "peers", "epoch", "slot", "rank", "health", "alarm", "tl",
))  # fmt: skip


@dataclass(frozen=True)
class Build:
    rows: int
    route_scale: float = 2.5  # routed_scaling_factor
    shared: bool = False  # + the shared expert
    tp: int = 1  # > 1: both all-reduces, the residual and the norm in the launch
    eps: float = 1e-5  # post_attention_layernorm (tp > 1)
    timeline: bool = False
    # the fault hook (tests): CTA ``fault_cta`` stalls ``fault_ticks`` (100 MHz) in slot ``fault_slot`` at epoch
    # ``fault_epoch``
    fault_ticks: int = 0
    fault_epoch: int = 0
    fault_slot: int = 0
    fault_cta: int = 0
    fault_rank: int = 0


def scratch_layout(s: int) -> dict:
    """Region -> (byte offset, bytes) for ``s`` rows. Every row count has its own bytes: a word is rewritten by each
    launch of its width, so no stale word outlives the tag's period while its width runs."""
    start = 0
    for n in range(1, s):
        start += sum(-(-p * 8 // 256) * 256 for p in st.region_pairs(n).values())
    return pair_layout(st.region_pairs(s).items(), align=256, start=start)


def scratch_bytes() -> int:
    """This kernel's scratch at every width: another stage's regions start here."""
    return -(-max(o + n for o, n in scratch_layout(st.MAX_S).values()) // 256) * 256


def peer_layout(s: int, tp: int) -> dict:
    """Peer region -> (byte offset in a rank's peer buffer, bytes); every row count its own, as in scratch."""
    start = PEER_AT + sum(sum(st.peer_pairs(n, tp).values()) * 8 for n in range(1, s))
    return pair_layout(st.peer_pairs(s, tp).items(), align=256, start=start)


def peer_bytes(tp: int) -> int:
    return max(o + n for o, n in peer_layout(st.MAX_S, tp).values())


@traced
def tell_ranks(health, bases):
    """This rank failed: every rank's health word FAILED := 1 before the launch ends."""
    if fx.thread_idx.x == 0:
        if ld_health(health, FAILED) != 0:
            for b in bases:
                bo.buffer_store(fx.Int32(1), rsrc(b + fx.Int64(HEALTH_AT)), FAILED, cache_modifier=CM_SYS)


def step_tag(epoch, slot):
    """The launch's tag: 2^24 step epochs x ``SLOTS`` (a mod-2^32 word)."""
    return (uniform(ld_i32(epoch, 0)) << 8) + slot + 1


_BUILDS: dict = {}


@warm_up.launcher
def build(key: Build):
    if key in _BUILDS:
        return _BUILDS[key]
    s = key.rows
    assert 1 <= s <= st.MAX_S, s
    lay = scratch_layout(s)
    sh, tp = int(key.shared), key.tp
    npk = s * (st.TOPK + sh)
    play = peer_layout(s, tp)
    hops2 = st.two_hop(s)

    @fx.struct
    class Early:
        xl: fx.Array[fx.Int32, s * st.XR // 2, 16]

    @fx.struct
    class Quant:
        xq: fx.Array[fx.Int32, s * st.XQ, 16]
        xs: fx.Array[fx.Int32, s * st.XSC, 16]

    @fx.struct
    class Down:
        interq: fx.Array[fx.Int32, npk * st.IQ, 16]
        intsc: fx.Array[fx.Int32, npk * st.UG_GROUPS, 16]

    @fx.union
    class Stage:
        early: Early
        quant: Quant
        down: Down

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, 2 * st.RED, 16]
        vals: fx.Array[fx.Float32, st.R_PARTS * st.E, 16]
        route: fx.Array[fx.Int32, s * 2 * st.TOPK, 16]
        eslot: fx.Array[fx.Int32, st.E, 16]
        expert: fx.Array[fx.Int32, st.max_u(s) + sh, 16]
        kof: fx.Array[fx.Int32, (st.max_u(s) + sh) * s, 16]
        hl: fx.Array[fx.Float32, s * 128 if tp > 1 else 1, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]

    assert lds_bytes(Lds) + lds_bytes(Stage) <= LDS_BYTES, lds_bytes(Lds) + lds_bytes(Stage)

    keyed = key_tuple(key, _SOURCES)
    name = f"ffn_mxfp8_h6144_i256_s{s}_sh{sh}_tp{tp}_t{int(key.timeline)}"
    if key.fault_ticks:
        name += f"_f{key.fault_rank}_{key.fault_epoch}_{key.fault_slot}_{key.fault_cta}_{key.fault_ticks}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def ffn(
        x: Int64, residual: Int64, post_norm: Int64, w_gate: Int64, bias: Int64, w13: Int64, w13s: Int64, w2: Int64,
        w2s: Int64, shw13: Int64, shw13s: Int64, shw2: Int64, shw2s: Int64, out: Int64, scratch: Int64, peers: Int64,
        epoch: Int64, slot: Int32, rank: Int32, health: Int64, alarm: Int64, tl: Int64,
    ):  # fmt: skip
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Lds).peek()
        area = alloc.allocate(Stage)
        early, quant, down = area.early.peek(), area.quant.peek(), area.down.peek()
        if const_expr(key.fault_ticks > 0):
            stall(key.fault_rank, key.fault_epoch, key.fault_slot, key.fault_ticks, rank, epoch, slot, key.fault_cta)
        mb = Mailbox(step_tag(epoch, slot) - 1, health, alarm, region_ids(st.REGIONS))
        c = {
            "S": s,
            "tid": tid,
            "lane": tid % 64,
            "wave": tid // 64,
            "route_scale": key.route_scale,
            "eps": key.eps,
            "shared": sh,
            "tp": tp,
            "rank": rank,
            "residual": residual,
            "post_norm": post_norm,
            "shw13": shw13,
            "shw13s": shw13s,
            "shw2": shw2,
            "shw2s": shw2s,
            "hl": lds.hl.ptr,
            "put": mb.put,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "x": x,
            "w_gate": w_gate,
            "bias": bias,
            "w13": w13,
            "w13s": w13s,
            "w2": w2,
            "w2s": w2s,
            "out": out,
            "red": lds.red.ptr,
            "vals": lds.vals.ptr,
            "route_l": lds.route.ptr,
            "eslot": lds.eslot.ptr,
            "expert": lds.expert.ptr,
            "kof": lds.kof.ptr,
            "xl": early.xl.ptr,
            "xq": quant.xq.ptr,
            "xs": quant.xs.ptr,
            "interq": down.interq.ptr,
            "intsc": down.intsc.ptr,
        }
        for region in lay:
            c[region] = sreg(scratch, lay[region][0], region)
        if const_expr(tp > 1):
            own = load_ptr64(peers, rank)
            for region in play:
                c[region] = preg(own, play[region][0], region)
        on, tls = key.timeline, lds.tls.ptr
        stamp_begin(on, tls, tid, TL_POINTS)
        c["mark"] = lambda k: stamp(on, tls, tid, k)
        if const_expr(tp > 1):  # noqa: SIM102 (a build switch, then a traced condition)
            if bid < st.SLICES:
                to = peer_bases(peers, tp)
                sums = [preg(b, play["arsum"][0], "arsum") for b in to] if const_expr(hops2) else None
                st.stage_slice(c, bid, [preg(b, play["ar"][0], "ar") for b in to], sums)
                stamp(on, tls, tid, 10)
        if (bid >= R0) & (bid < R0 + st.R_TASKS):
            st.stage_router(c, bid - R0, st.router_loads(c, bid - R0))
            stamp(on, tls, tid, 1)
        if const_expr(tp > 1):
            st.load_quant(c)
        else:
            st.stage_quant(c)
        stamp(on, tls, tid, 2)
        if (bid >= T0) & (bid < T0 + s):
            st.route_parts(c, bid - T0)
            stamp(on, tls, tid, 3)
            st.stage_route(c, bid - T0)
            stamp(on, tls, tid, 4)
        if const_expr(sh):
            st.init_shared(c)
            if (bid >= SH0) & (bid < SH0 + st.UG_GROUPS):
                st.run_ug(c, bid - SH0, st.UG_GROUPS, BLOCKS)
                stamp(on, tls, tid, 11)
        nt = st.load_route(c)
        stamp(on, tls, tid, 5)
        # the routed experts' tasks, past the shared expert's: the CTAs that ran those come last
        turn = BLOCKS - 1 - bid
        if const_expr(sh):
            busy = (bid >= SH0) & (bid < SH0 + st.UG_GROUPS)
            turn = busy.select(BLOCKS - st.UG_GROUPS + bid - SH0, (bid < SH0).select(turn - st.UG_GROUPS, turn))
        st.run_ug(c, sh * st.UG_GROUPS + turn, nt * st.UG_GROUPS, BLOCKS)
        stamp(on, tls, tid, 6)
        if const_expr(tp > 1):
            # loaded here, not held in SGPRs from the start
            bases = peer_bases(peers, tp)
            c["final_peer"] = [preg(b, play["final"][0], "final") for b in bases]
            c["outsum_peer"] = [preg(b, play["outsum"][0], "outsum") for b in bases] if const_expr(hops2) else None
        dops = st.down_loads(c, bid, nt, c["wave"])
        st.load_inter(c)
        stamp(on, tls, tid, 7)
        st.stage_down(c, bid, nt, dops)
        stamp(on, tls, tid, 8)
        stamp(on, tls, tid, 9)
        if const_expr(tp > 1):
            if bid < st.SLICES:
                st.stage_final(c, bid)
                stamp(on, tls, tid, 12)
            tell_ranks(health, bases)
        stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        x: Int64, residual: Int64, post_norm: Int64, w_gate: Int64, bias: Int64, w13: Int64, w13s: Int64, w2: Int64,
        w2s: Int64, shw13: Int64, shw13s: Int64, shw2: Int64, shw2s: Int64, out: Int64, scratch: Int64, peers: Int64,
        epoch: Int64, slot: Int32, rank: Int32, health: Int64, alarm: Int64, tl: Int64,
        stream: fx.Stream = fx.Stream(None),
    ):  # fmt: skip
        _ = keyed
        ffn(
            x, residual, post_norm, w_gate, bias, w13, w13s, w2, w2s, shw13, shw13s, shw2, shw2s, out, scratch, peers,
            epoch, slot, rank, health, alarm, tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)  # fmt: skip

    ABI.check(ffn, launch)
    _BUILDS[key] = launch
    return launch
