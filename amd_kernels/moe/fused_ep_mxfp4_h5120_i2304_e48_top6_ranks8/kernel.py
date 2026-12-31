# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# Protocol adapted from AITER ``mega_moe_small_m.py`` (ROCm/aiter#7788).
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Fused expert-parallel MoE layer: dispatch, GEMM1 (+ clamp-SwiGLU + MXFP8 quant), GEMM2 (+ route weights) and combine in
one persistent launch per rank (MXFP8 x MXFP4 on the gfx950 scaled MFMA, H 5120, I 2304, ``epr`` local experts, top 6).

The tile bodies, quantization and counter handshakes are those of ``moe/mxfp4_h5120_i2304_e48_top6/kernel.py``; the
symmetric-heap protocol (expert-owner row push, remote per-expert record counters, source arrival flags, combine by
peer writes) follows ROCm/aiter#7788 (``mega_moe_small_m.py``) with the changes below.

Memory (per rank: a hipMalloc pool mapped on every peer by IPC, ``pool_layout``, and uncached control words): a receive
arena with one fp8 row (+ e8m0 scales) per (source rank, token), written once per destination rank that owns an expert
of the token; per local expert a list of 8-byte route records ``(row | slot << 24, weight)`` filled through a remote
atomic counter (``cnt``, one memory channel each, double-buffered by call parity); the combine inbox
``[token, slot, 5120]`` bf16 that the peers' GEMM2 tiles write; per-source arrival flags and finish counters.

One call, per rank: workgroups ``[0, nd)`` dispatch their tokens (the last wave claims the record slots while the other
waves quantize and push rows; from ``LATE_CLAIM`` tokens it claims a route's slot once every pushing wave saw its rows
acknowledged, so an expert's slot order follows arrival; with ``compile_fused(early_claims=True)``, the 64-row tier of
``ExpertParallel(early_claims=True)``, it claims every slot at once: faster under uniform routing, slower under skewed
routing, where the arrival order helps); the last of them stores the rank's arrival
flag into every rank's control words (a two-level local ticket, no remote atomic contention). All ``nw`` workgroups then
wait for the flags of all ranks (in the 8-wave tiers waves 1-7 meanwhile read the weights of the workgroup's first GEMM1
tile into the caches), scan the experts' row counts into a block table (blocks of ``bm`` rows of one expert) in LDS and
pop work items: GEMM1 tiles block-major, then GEMM2 tiles block-major (a GEMM2 tile waits for its block's GEMM1 tiles,
its weight loads are in flight meanwhile). In the 64- and 128-row tiers, when some expert has several blocks, XCD ``y``
owns the run of blocks ``[y nblk / 8, (y + 1) nblk / 8)`` (its GEMM1 tiles, then its GEMM2 tiles), so the XCD's L2
serves an expert's weights to all of its blocks, and an expert's tiles in the run go column tile by column tile (the
blocks of a column tile back to back: ``compile_fused(tile_major=True)``, the calls from ``host.TILE_MAJOR_FROM`` sized
tokens); a workgroup claims its next item of the own queue while it runs the current one, except the queue's last
``SYNC_TAIL`` items, which it claims when the current item ends (left unclaimed, they stay available to the workgroups
of an XCD whose queue ran dry); a workgroup whose own queue is empty takes from the queue with the most items left.
Otherwise the first ``nw`` items come from one queue per XCD, the rest from one global queue, so a started workgroup
never waits for an item no running workgroup can take. A GEMM2 tile stages its route-weighted bf16 rows in LDS
and stores them in 16-byte write-through stores into the token owner's inbox, and retires once they completed (with the
MXFP8 return in the 128-row tier the workgroup's next routed GEMM2 tile waits for them after its K loop, ``DRET_BM``:
a wave's vector memory operations complete in issue order, so the loop's ``s_waitcnt vmcnt`` for its weight loads
already covers them; any other item, and the end of the work loop, retires the pending tile first);
the last block adds 1 to this rank's finish counter on every rank. Once every rank's finish counter arrived, the combine
reduces the tokens (in the 8-wave tiers spread over every thread of the launch): the six slots in slot order, one bf16
rounding, no atomics into outputs. The last workgroup to retire resets the counters (a two-level ticket). A call ends
only after every rank's GEMM2 finished, so no rank starts the next call's dispatch while a peer still reads its arena; a
call needs no fences (every cross-rank store is a system-scope write-through store whose completion is waited for before
its flag).

Record decode (``compile_fused(dec_rec=True)``, the 64- and 128-row tiers of ``ExpertParallel(record_decode=True)``):
the scan also stores one 32-byte record per expert after the plan words (rows, first block, end block, first unit, and
the rows over the blocks as quotient and remainder); an item reads its expert's record in two LDS loads issued
together, takes its row count as the quotient plus one below the remainder and its tile-major (and shared column)
position from an f32 reciprocal, so its decode runs no integer division (the same items).

Shared expert (``compile_fused(shared_expert=True)``, MXFP8 input, every tier): the weights hold the layer's FP8 e4m3
shared expert after the local experts (``host.fp8_shared_layout``: two expert slots of weights, one of 1x32 e8m0
scales), which the launch runs on the rank's ``m`` own rows with weight 1. The plan counts it as its first expert, with
``m`` rows in blocks of the launch's rows up to ``SHARED_MAX_BM`` (64 in the 128-row tier: the 128-row FP8 bodies
spill; its blocks then come first in the GEMM2 operand scratch), so its tiles are ordinary queue items and its blocks
come first in the queues (an FP8 item takes about twice a routed item's time). Its items run a second copy of the two
tile bodies with 8-dword FP8 weight operands: GEMM1 reads the rank's own input rows (no dispatch, no records), GEMM2
returns to inbox row 6 of the own pool, which the combine adds after the routed slots (one rounding). Its rows need no
dispatch, so with at most ``SHARED_EARLY`` blocks the workgroups that do not dispatch run its GEMM1 tiles before the
arrival wait (non-temporal weight loads) and the queue skips them; the XCD runs are then split over the routed blocks
only. In the 128-row tier all of its GEMM1 tiles run there (cached weight loads, its blocks share them; its FP8 GEMM1
body inside the work loop would make the routed 128-row GEMM1 body spill), and the same split applies; its GEMM2
tiles run in XCD 0's run, or (``compile_fused(shared_split=True)``) go to the 8 XCD queues by column tile (column c to
queue c mod 8, all shared blocks of a column back to back, between the run's GEMM1 and routed GEMM2 tiles), so every
FP8 w2 column tile is read on one XCD: faster under uniform and Zipf routing and the decode popularity, slower when one
rank receives every route (the benchmark's hot routing). A pool with the shared expert has 7 inbox rows per token
(``nslot``) in every call, also in a call that does not run it (its routed rows keep their places, row 6 is not read),
so the ranks need not agree on which calls run it.

MXFP8 return (``compile_fused(retfp8=True)``, the calls of ``ExpertParallel(fp8_return=True)`` in the 128-row tier and
the 64-row calls from ``host.FP8_RETURN_FROM`` sized tokens): a GEMM2 tile
quantizes its route-weighted bf16 rows to MXFP8 (e4m3 with one e8m0 per 32 columns, from four lanes' amax) and returns
8 code bytes per lane into the ``slots8`` inbox of the token's rank (the e8m0 bytes of 128 columns from the first lane
of 16): 5280 instead of 10240 bytes per row over xGMI. The launch's dispatch stores its tag ``2 ep + 1`` into
``CTL_RF8`` of every rank (odd, so a word no call wrote, 0, never matches, also when the epoch wraps), and every
workgroup reads all ranks' words after the arrival wait: the rows go back as MXFP8 only when
every rank's call returns MXFP8 (one decision for the whole call, the same on every rank), else as bf16, so the ranks
may run different tiers. With ``compile_fused(reg_epi=True)`` (``ExpertParallel(reg_epilogue=True)``) the routed
GEMM2 tiles quantize from their accumulators instead (a lane holds 4 consecutive columns of a row per 16-column tile,
a row's amax over its 4 lanes takes two permlane swaps) and stage the codes (the bf16 rows when the call returns bf16)
and a row's 8 e8m0 bytes in an LDS tile above the ring and the activation scales; the returns are then 16-byte stores
of whole 256-byte rows and one 8-byte store of the e8m0 bytes, the same bytes as the default.

MXFP4 dispatch (``compile_fused(a4=True)``, the calls of ``ExpertParallel(fp4_dispatch=True)`` with a rows hint above
``host.FP4_DISPATCH_HINT``, so the 64- or 128-row tier on every rank): the dispatch quantizes each routed row to MXFP4
(per 32 columns the e8m0 of ``ceil_pow2(amax * fp32(1 / 6))`` from two threads' amax, e2m1 codes nearest even; bf16 rows
directly, MXFP8 rows from their values) and pushes 2560 code bytes and 160 e8m0 bytes per row (5120 and 160 as MXFP8)
into arena rows of ``H / 2`` bytes; the routed GEMM1 reads them as the FP4 operand of the scaled MFMA (FP4 x FP4, half
the MFMA cycles of FP8 x FP4) through a ring of 64 bytes per row and K step. The shared expert's GEMM1 reads the MXFP8
input rows as before, and GEMM1's output (GEMM2's input) stays MXFP8 unless ``fp4_gemm2`` (below). The ranks decide from
the hint alone, so every rank must pass the same hint: the dispatch stores its ``_rf_tag`` into ``CTL_RF4`` of every
rank, and workgroup 0 of an
MXFP4 call traps (``s_trap``) after the arrival wait when some rank's call did not send MXFP4 rows, instead of reading
rows of the other format. The scale rule and the e2m1 rounding follow ROCm/aiter's MXFP4 quantization
(``per_1x32_mx_quant``), the one its MegaMoE a4w4 dispatch uses.

Mixed blocks (``compile_fused(mix=True)``; a pool with ``mixed_blocks``: the 64-row tier's calls with MXFP4 rows from
``host.MIX_FROM`` sized tokens): a GEMM1 item costs about the same full or partial (its K loop is latency-bound), so a
routed expert with more than 64 rows gets 128-row blocks, run by the 128-row tier's tile bodies (``MIX_CFG``), and pays
half the items and weight reads; the other experts and the shared expert keep 64-row blocks. The plan stores each
expert's first 16-row unit of the GEMM2 operand scratch (``UNITS``), and an item picks its body by its expert's row
count. The 64-row bodies then take the thread id from an opaque copy (``MIX_TID``), so that neither body set holds
hoisted lane offsets over the other (with the plain one the launch spills 6-12 VGPRs).

FP4 x FP4 GEMM2 (``compile_fused(a4g2=True)``, the calls with MXFP4 rows of ``ExpertParallel(fp4_gemm2=True)``, also
a mixed launch's 128-row bodies): GEMM1's epilogue writes the routed experts' clamp-SwiGLU output as MXFP4 with the
dispatch's rule (e8m0 of ``ceil_pow2(amax / 6)`` per 32 columns, e2m1 nearest even), directly in the FP4 operand order
(one lane exchange per 32-column pair, then one dword store per lane); the routed GEMM2 then runs FP4 x FP4: a 16-row
tile's K step is one 1 KB LDS slot and one ``ds_read_b128``, at half the MFMA cycles, and the 128-row tier's GEMM2
activation ring has ``host.A4G2_NB2_128`` stages in the LDS of 3 MXFP8 ones. The shared expert keeps its MXFP8 bodies.
The activations never leave the rank, so the option is rank-local.

Limit (uniform routing, ``AKR_EP_TRACE=1`` phases): up to 192 tokens per rank the HBM weight stream binds (87-94 % of
the measured 7.15 TB/s inside the GEMM loops, 71-77 % over the call: arrival, tail and the first tile leave HBM idle);
from 384 tokens the return grows, most of it overlapping the GEMM2 weight stream.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.rocdl.experimental import sched_vgpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

H, I, E, TOPK = 5120, 2304, 48, 6  # E: the default local expert count (EPLB: any count up to NE_MAX per rank)
NE_MAX = 63  # the plan's wave scan and the counters hold up to 63 experts
LIMIT = 10.0
KT1, KT2 = H // 128, I // 128  # 128-K MFMA steps of GEMM1 / GEMM2
SC1 = 16  # cache policy bit: device-scope (write-through) stores
SYS = 0x11  # sc0 | sc1: system-coherent loads / write-through stores
READY_STRIDE = 256  # bytes between two blocks' counters (ready count, then consumer count)
TRACE = False  # True: phase timestamps of every workgroup (benchmark_timeline.py sets it before the first compile)
TRACE_WORDS = 32  # i32 words per workgroup, from word 4096 of the local state: 16 i64 timestamps and sums
SPIN_TRAP = 0  # > 0 (debug builds): s_trap after that many polls of the dispatch's ack wait; 0: no bound
TM = 1024  # tokens per rank the arenas hold
CNT_STRIDE = 256  # bytes between two expert counters: one remote atomic stream per memory channel
CTL_CNT = 0  # control words (uncached memory the peers write): per call parity 64 expert counters,
CTL_ARRIVE = 2 * 64 * CNT_STRIDE  # the dispatch arrival flag of every source rank (64 B apart),
CTL_FIN = CTL_ARRIVE + 16 * 64  # and its finish counter
CTL_RF8 = CTL_FIN + 16 * 64  # and, from a call that returns its rows in MXFP8, the call's _rf_tag
CTL_RF4 = CTL_RF8 + 16 * 64  # and, from a call that sends its rows as MXFP4, the call's _rf_tag
CTL_BYTES = 65536
ARRIVE_GROUPS = 16  # workgroups of the dispatch count themselves in this many groups, the last of each in a final counter
LOC_EP, LOC_RETIRE, LOC_DONE = 0, 32, 48  # word indices of the local state
LOC_QH = 2560  # the first-wave work-queue heads of the 8 XCDs (per-XCD queues: the queue heads), 16 words apart
LOC_QG = 96  # the work-queue head of the items after the first wave
XCDS = 8
LOC_RETIRE_G = 1024  # the retire counters of RETIRE_GROUPS workgroup groups, 16 words apart
LOC_ARR_G, LOC_ARR = 2048, 80  # the dispatch's group counters (16 words apart) and its final counter
RETIRE_GROUPS = 16
PF_WIN = 2  # 8-wave tiers, arrival wait: K steps of weight prefetch loads in flight per wave
PF_STEPS = 8  # K steps of the first GEMM1 tile the prefetch may read
DRET_BM = 128  # the late retire (module docstring) from this bm: 612 / 720 tokens -2.3 / -3.2 us; bm 64: +0.1..+0.5
W_CM, WHOT_CM = 2, 0  # cache policy of a single-block / multi-block expert's weight loads (2: nt)
WS_CM, WSHOT_CM = 2, 0  # cache policy of their weight-scale loads (WS_CM from WS_NT_BM rows)
WS_NT_BM = 64  # below, single-block experts load weight scales cached (16- / 32-row tiers: 2-4 % faster)
ARRV = 528  # byte offset in the plan region of LDS: 1 once wave 0 saw every rank's rows
NEXP = 768  # byte offset in the plan region of LDS: inclusive count of the experts that have rows
ROW_SKIP = 128  # tiles of at least this many rows skip the MFMAs of their 16-row tiles without rows (no gain below)
TILE_TID = 128  # tiles of at least this many rows take the thread id from an opaque copy (removes their spills)
SYNC_TAIL = 128  # per-XCD queues' items claimed late (module docstring); 64 / 256 / all late measured slower (8 ranks)
TAIL_LIM = 1284  # byte offset in the plan region of LDS: the first late item of the own queue
LOC_QX = 2688  # scratch word of the discarded early claims of the own queue's last items
MIX_CFG = dict(kw=1, pf1=2, ni=2, nb1=3, pf2=3, nb2=3)  # mixed blocks (module docstring): the 128-row bodies' tiles
MIX_TID = 64  # mixed blocks: TILE_TID of the 64-row bodies (with the plain thread id the launch spills 6-12 VGPRs)
UNITS = 1024  # (mixed launch) byte offset in the plan region of LDS: per plan expert its first 16-row unit of the
# operand scratch (in PLAN_IDS' space: the dispatch is over)
LATE_CLAIM = 160  # from this many tokens the late claim (module docstring)
LATE_CLAIM_BM = 128  # early_claims applies below this bm (8 ranks, epr 49: early claims at 612-720 tokens lose 4-6 us)
SHARED_MAX_BM = 64  # the shared expert's largest block: its 128-row FP8 bodies spill (the 128-row tier runs it in
# 64-row blocks, the 64-row tier's FP8 bodies with that tier's ring stages SHARED_NB1 / SHARED_NB2)
SHARED_NB1, SHARED_NB2 = 4, 6  # GEMM1 / GEMM2 ring stages of its 64-row bodies in a launch of larger blocks
SHARED_PF1, SHARED_PF2 = 1, 3  # K-step prefetch of its GEMM1 / GEMM2 bodies: deeper GEMM1 / shallower GEMM2 spill
SHARED_TILE_TID = 64  # TILE_TID of its bodies (the 64-row tier spills without)
SHARED_EARLY = 4  # up to this many shared blocks run GEMM1 before the arrival wait (2 and 8 measured slower)


def _rf_tag(ep):
    """Call ``ep``'s value in ``CTL_RF8`` / ``CTL_RF4``: odd, never the 0 of a word no call wrote."""
    return ep * 2 + 1


def pool_layout(world: int, epr: int = E, nslot: int = TOPK) -> dict:
    """Byte offsets of a rank's pool: receive rows, their scales, route records, combine inbox (``nslot`` rows per
    token), and the MXFP8 inbox of the routed slots (codes ``[TM, 6, 5120]``, then e8m0 ``[TM, 6, 160]``; a pool
    without ``fp8_return`` ends at ``slots8``)."""
    rx = 0
    rxs = rx + world * TM * H
    meta = rxs + (world * TM * (H // 32) + 4095) // 4096 * 4096
    slots = meta + (epr * world * TM * 8 + 4095) // 4096 * 4096
    slots8 = slots + (TM * nslot * H * 2 + 4095) // 4096 * 4096
    total = slots8 + TM * TOPK * (H + H // 32)
    return {"rx": rx, "rxs": rxs, "meta": meta, "slots": slots, "slots8": slots8, "total": total}


def max_blocks(world: int, block_m: int, epr: int = E) -> int:
    """Bound on the row blocks one rank can receive: every one of its experts pads by < ``block_m`` rows."""
    return world * TM * TOPK // block_m + epr


def scratch_sizes(world: int, epr: int = E, shared_expert: bool = False) -> tuple[int, int]:
    """(GEMM2 operand rows, block counters) of a rank's scratch; ``shared_expert``: and the shared expert's blocks."""
    return (max_blocks(world, 128, epr) * 128 + (TM + 128) * int(shared_expert),
            max_blocks(world, 16, epr) + 1 + TM // 16 * int(shared_expert))


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


_ALU_CROSSES = 0x406  # sched_barrier mask: VALU, SALU, transcendental may cross (VMEM, LDS, MFMA keep source order)

# bm 128 pins each MFMA result quad q to v[128 + 4q] (GEMM1 32 quads, GEMM2 16), inside the empty-tile skip branch
# only: unpinned, the accumulators interleave with the operand ring in the 256 VGPRs of two waves per SIMD and
# spill; a pin on the accumulator before the branch or on the merged value after it splits the K loop's branches.
# gfx950, FlyDSL 0.5.5, bm 128 spilled VGPRs / scratch bytes per lane: 2 / 12 (MXFP8 rows) and 3 / 16 (bf16 rows)
# with this pin, 7 / 32 unpinned; pinned before / after the branch 0-3 spills, but 1129 -> ~4280 branches and
# 0.4-1.1 % slower. All bm 128 MFMAs write v[128:256).
PIN_VGPR_BM, PIN_VGPR_BASE = 128, 128


def _pin_at(bm, q):
    """The first register of accumulator quad ``q`` in a ``bm``-row tile (None: not pinned)."""
    return PIN_VGPR_BASE + 4 * q if bm == PIN_VGPR_BM else None


def _mfma(a, b, acc, sa, sb, byte, *, w_first, live=None, tile=0, bm=0, w8=False, a4=False, vgpr=None):
    """Scaled 16x16x128 MFMA, FP4 (``w8``: FP8, 8-dword operand) weights x FP8 activations (``a4``: FP4, 4-dword
    operand). ``w_first``: the weights are operand A (output ``[weight column, row]``); ``byte`` picks the weight
    scale's byte (op_sel). ``live``: a wave-uniform count of the block's 16-row tiles that hold rows; in a tile of
    ``bm >= ROW_SKIP`` rows the MFMA of row tile ``tile`` is skipped by a scalar branch when ``tile >= live`` (its
    accumulator then holds values that no store reads). ``vgpr``: the result is pinned to ``v[vgpr:vgpr+4]``, inside
    the skip branch."""
    assert w_first or not w8
    assert not a4 or w_first and not w8
    c = Vec.filled(4, 0.0, fx.Float32) if acc is None else acc
    cbsz, blgp = (0 if w8 else 4, 4 if a4 else 0) if w_first else (0, 4)
    op_a, op_b = (byte, 0) if w_first else (0, byte)
    ty = T.vec(4, T.f32)

    def mfma():
        fx.rocdl.sched_barrier(_ALU_CROSSES)
        r = fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            ty, [_raw(a), _raw(b), _raw(c), cbsz, blgp, op_a, _raw(sa), op_b, _raw(sb)],
        )
        if vgpr is not None:
            r = sched_vgpr(_raw(r), regnum=vgpr)
        fx.rocdl.sched_barrier(_ALU_CROSSES)
        return r

    if not (bm >= ROW_SKIP and live is not None and tile > 0):
        return mfma()
    run = arith.cmpi(arith.CmpIPredicate.ugt, _raw(fx.Int32(live)), _raw(fx.Int32(tile)))
    op = scf.IfOp(run, [ty], has_else=True)
    with ir.InsertionPoint(op.then_block):
        scf.YieldOp([_raw(mfma())])
    with ir.InsertionPoint(op.else_block):
        scf.YieldOp([_raw(c)])
    return op.results[0]


def _hold(xs):
    """Scheduling fence between the last MFMA and the epilogue that reads the accumulators."""
    fx.rocdl.sched_barrier(0)
    return list(xs)


def _vcopy(x):
    """An opaque VGPR copy of the i32 ``x`` (LLVM cannot look through it)."""
    return fx.Int32(llvm.inline_asm(T.i32, [_raw(fx.Int32(x))], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True))


def _tile_tid(bm, lim=TILE_TID):
    """The thread id; in a tile of ``bm >= lim`` rows an opaque copy, so LLVM rebuilds the lane-dependent offsets
    of a tile body in each tile instead of hoisting them out of the work loop and holding them in registers (or
    scratch)."""
    return fx.thread_idx.x if bm < lim else _vcopy(fx.thread_idx.x)


def _lds_ptr(base, off):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(base + off)))


def _load8(rsrc, off, soff, plane=64):
    """K [16 q, 16 q + 16) and [64 + 16 q, 80 + 16 q) of a 128-K step (lane group q) as one 8-dword MFMA operand: the
    FP8 operand layout of the scaled MFMA, which pairs with the FP4 operand's K [32 q, 32 q + 32). ``plane``: bytes
    between the two 16-byte halves."""
    lo = Vec(buffer_ops.buffer_load(rsrc, off, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    hi = Vec(buffer_ops.buffer_load(rsrc, off + plane // 4, vec_width=4, dtype=fx.Int32, soffset_bytes=soff))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _kload(rsrc, idx, off_bytes, cm, width):
    """A K-loop load of ``width`` dwords per lane at dword index ``idx`` plus ``off_bytes``: the offset goes into the
    lane index (the instruction's offset field or one VALU add), not into a scalar-offset register written per step."""
    return buffer_ops.buffer_load(rsrc, idx + off_bytes // 4, vec_width=width, dtype=fx.Int32, cache_modifier=cm)


def _wload(rsrc, idx, off_bytes, cm, w8):
    """A K-loop weight operand: 4 dwords of FP4, or (``w8``) 8 dwords of FP8 from two 16-byte halves 1 KB apart."""
    if not w8:
        return _kload(rsrc, idx, off_bytes, cm, 4)
    lo = Vec(_kload(rsrc, idx, off_bytes, cm, 4))
    hi = Vec(_kload(rsrc, idx + 256, off_bytes, cm, 4))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _dma(rsrc, lds_addr, voff, soff):
    """Async ``buffer_load ... lds``: 16 bytes per lane into LDS at the wave-uniform ``lds_addr`` + 16 * lane; the
    caller closes the stage with ``asyncmark`` and waits with ``wait_asyncmark``."""
    lds = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_addr))))
    fx.rocdl.raw_ptr_buffer_load_async_lds(rsrc, lds.result, fx.Int32(16).ir_value(), fx.Int32(voff).ir_value(),
                                           fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(),
                                           aux=convert_to_mlir_attr(0))


def _lds_load8(base, lo_off, hi_off, hi_base=None):
    """Two 16-byte LDS reads as one 8-dword MFMA operand (the high one from ``hi_base`` if given)."""
    lo = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, lo_off), alignment=16))
    hi = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base if hi_base is None else hi_base, hi_off), alignment=16))
    return Vec.from_elements([lo[j] for j in range(4)] + [hi[j] for j in range(4)], fx.Int32)


def _step_lanes(lanes, k, addrs):
    """Opaque copies of the lane-dependent LDS addresses ``addrs`` for the reads of K step ``k``, made once per step
    (kept in ``lanes``); used in tiles of ``bm >= ROW_SKIP`` rows. Their MFMA skip branches split the K loop into many
    blocks, and an address that LLVM computes once and shares between the steps of a ring stage is not folded into
    the offset field of a read in another block: one register per read offset stays live over the K loop (spilled).
    A read at a step's copy plus a constant keeps the constant in its offset field."""
    if k not in lanes:
        lanes[k] = [_vcopy(a) for a in addrs]
    return lanes[k]


_NNAN = None


def _fminmax(a, b, hi):
    """min (max if ``hi``) of two f32 values as one v_min / v_max (minnum / maxnum, nnan: no NaN quieting). Equal to
    ``select(a < b, a, b)`` for non-NaN inputs; NaN inputs (only from non-finite activations or weights) are outside the
    contract."""
    global _NNAN
    if _NNAN is None:
        _NNAN = ir.Attribute.parse("#arith.fastmath<nnan>")
    f = arith.maxnumf if hi else arith.minnumf
    return fx.Float32(f(_raw(fx.Float32(a)), _raw(fx.Float32(b)), fastmath=_NNAN))


def _clamp_silu_mul(g, u):
    g = _fminmax(g, LIMIT, False)
    u = _fminmax(_fminmax(u, LIMIT, False), -LIMIT, True)
    e = fx.Float32(fx.rocdl.exp2(T.f32, _raw(g * fx.Float32(-1.4426950408889634))))
    r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(fx.Float32(1) + e)))
    return (g * r) * u


def _e8m0(amax, inv_max=1.0 / 448.0):
    """e8m0 exponent of ceil_pow2(amax / 448) (``inv_max``: times fp32(``inv_max``), 1 / 6 for MXFP4), floored at 1;
    255 (NaN / Inf) is not bumped."""
    u = (amax * fx.Float32(inv_max)).bitcast(fx.Int32)
    e = (u >> 23) & 255
    bump = ((u & 0x7FFFFF) != 0) & (e < 255)
    e = bump.select(e + 1, e)
    return (e < 1).select(fx.Int32(1), e)


def _fp8(old, a, b, scale, hi):
    """v_cvt_scalef32_pk_fp8_f32: (a, b) / scale -> 2 e4m3 into the low (``hi`` False) or high half of ``old``."""
    ty = ir.VectorType.get([2], ir.IntegerType.get_signless(16))
    old_v = llvm.bitcast(ty, fx.as_ir_value(old))
    res = llvm.call_intrinsic(ty, "llvm.amdgcn.cvt.scalef32.pk.fp8.f32",
        [old_v, fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], [])
    return fx.Int32(llvm.bitcast(T.i32, res))


def _fp4x2(old, a, b, scale, sel):
    """v_cvt_scalef32_pk_fp4_f32: (a, b) / scale -> 2 e2m1 (nearest even, saturating; ``a`` the low nibble) into byte
    ``sel`` of ``old``."""
    res = llvm.call_intrinsic(T.i32, "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
        [fx.as_ir_value(old), fx.as_ir_value(a), fx.as_ir_value(b), fx.as_ir_value(scale), fx.Int32(sel).ir_value()],
        [], [])
    return fx.Int32(res)


def _fp8x2_f32(word, scale, hi):
    """v_cvt_scalef32_pk_f32_fp8: the e4m3 bytes 0, 1 (``hi``: 2, 3) of ``word`` times ``scale`` -> two f32."""
    r = Vec(llvm.call_intrinsic(T.vec(2, T.f32), "llvm.amdgcn.cvt.scalef32.pk.f32.fp8",
                                [fx.as_ir_value(word), fx.as_ir_value(scale), fx.Boolean(hi).ir_value()], [], []))
    return [fx.Float32(r[0]), fx.Float32(r[1])]


_SCAN_DPP = ((0x111, 0xF, True), (0x112, 0xF, True), (0x114, 0xF, True), (0x118, 0xF, True),
             (0x142, 0xA, False), (0x143, 0xC, False))


def _wave_incl_scan(x):
    """Inclusive prefix sum of an i32 over the 64 lanes of a wave (DPP, no LDS)."""
    from flydsl._mlir.dialects import rocdl

    zero = _raw(fx.Int32(0))
    for ctrl, row_mask, bound in _SCAN_DPP:
        x = x + fx.Int32(rocdl.update_dpp(T.i32, zero, _raw(x), ctrl, row_mask, 0xF, bound))
    return x


def _tensor_addr(t):
    return fx.Int64(fx.ptrtoint(fx.get_iter(t)))


def _atomic_agent(op, addr, value):
    ptr_ty = fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4)
    ptr = fx.inttoptr(ptr_ty, fx.Int64(addr))
    return fx.Int32(llvm.AtomicRMWOp(op, ptr.llvm_ptr, fx.Int32(value).ir_value(), llvm.AtomicOrdering.monotonic,
                                     syncscope="agent", alignment=4).result)


def _poll(addr):
    """Thread 0's first read of the counter at ``addr`` (device scope; the other lanes' out-of-range offset drops
    theirs), issued before the tile's loads so its latency overlaps them: ``_await`` consumes it."""
    rsrc = buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=8)
    off = (fx.thread_idx.x == 0).select(fx.Int32(0), fx.Int32(0x7FFFFFF0))
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.raw.ptr.buffer.atomic.add.i32",
                                        [_raw(fx.Int32(0)), _raw(rsrc), _raw(off), _raw(fx.Int32(0)),
                                         _raw(fx.Int32(SC1))], [], []))


@flyc.jit
def _await(addr, need, got, nap=2):
    """Thread 0 spins from the first read ``got`` until the counter reaches ``need`` (every producer stored its rows
    write-through, then counted); the workgroup waits at a barrier. No acquire fence: no load of this launch touched
    the producers' lines before the wait."""
    if fx.thread_idx.x == 0:
        while got < need:
            fx.rocdl.s_sleep(nap)
            got = _atomic_agent(llvm.AtomicBinOp.add, addr, 0)
    fx.gpu.barrier()


@flyc.jit
def _signal(addr):
    """Count this workgroup at the counter ``addr``: its stores retire first."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    fx.gpu.barrier()
    if fx.thread_idx.x == 0:
        _atomic_agent(llvm.AtomicBinOp.add, addr, 1)




def _sel(vals, idx):
    """``vals[idx]`` of a list of i64 values (the ranks' addresses) by a select chain."""
    r = vals[0]
    for i in range_constexpr(1, len(vals)):
        r = (idx == i).select(vals[i], r)
    return r


def _gptr(addr, dtype=fx.Int32, alignment=4):
    ptr_ty = fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(addr))


def _atomic_sys_add(addr, value):
    """System-scope fetch-and-add on an i32 word (a peer's control word); returns the old value."""
    return fx.Int32(fx.atomic_add(_gptr(addr), fx.Int32(value), syncscope=fx.rocdl.SyncScope.OneAs))


def _load_sys(addr):
    """Volatile system-visible i32 load (a counter another rank or workgroup updates)."""
    return fx.Int32(fx.generic_load(_gptr(addr), volatile=True, memory_order=fx.AtomicOrdering.Monotonic,
                                    syncscope=fx.rocdl.SyncScope.OneAs))


def _store128_sys(addr, data):
    """System-scope write-through store of 16 bytes (the caller waits for it with ``s_waitcnt vmcnt(0)``). LLVM does
    not see the store inside the asm, so the asm itself holds the 2 wait states the ISA requires before a VALU writes
    the data VGPRs (``s_nop 1``)."""
    llvm.InlineAsmOp(None, [_raw(fx.Int64(addr)), _raw(data)], "global_store_dwordx4 $0, $1, off sc0 sc1\ns_nop 1",
                     "v,v", has_side_effects=True)


def _store64_sys(addr, value):
    """System-scope write-through store of 8 bytes (a peer's inbox or route record)."""
    fx.generic_store(_gptr(addr, fx.Int64, 8), fx.Int64(value), memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope=fx.rocdl.SyncScope.OneAs)


@functools.cache
def _retire_fin_for(world):
    @flyc.jit
    def retire(addr, consumers, done, nblk, ctls, me):
        """A GEMM2 tile's last act (its stores retired): counts itself at ``addr + 4``; the last of the block's
        ``consumers`` resets the block's counters and counts the block at ``done``; the last block adds 1 to the
        finish word of this rank on every rank."""
        if fx.thread_idx.x == 0:
            old = _atomic_agent(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
            if old == consumers - 1:
                _atomic_agent(llvm.AtomicBinOp.xchg, addr, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)
                blocks = _atomic_agent(llvm.AtomicBinOp.add, done, 1)
                if blocks == nblk - 1:
                    for r in range_constexpr(world):
                        _atomic_sys_add(ctls[r] + (CTL_FIN + 64 * me), 1)

    return retire


@functools.cache
def _retire_pending_for(world, tn):
    """``flush(pend, ready, done, nblk, ctls, me)`` (``DRET_BM``): waits for the stores of the workgroup's pending
    routed GEMM2 tile, if any (the words at ``pend``: 1 while one is pending, then its block), and retires it."""
    retire = _retire_fin_for(world)

    @flyc.jit
    def flush(pend, ready, done, nblk, ctls, me):
        if _plan_u(pend, 0) > 0:
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            retire(ready + fx.Int64(_plan_u(pend, 4)) * READY_STRIDE, H // tn, done, nblk, ctls, me)
            if fx.thread_idx.x == 0:
                llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(pend, 0), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()

    return flush


def _dpp(v, ctrl):
    """The i32 ``v`` of the lane that DPP ``ctrl`` selects (0 outside the row): a VALU move, no LDS round trip."""
    return fx.Int32(rocdl.update_dpp(T.i32, llvm.mlir_undef(T.i32), fx.as_ir_value(fx.Int32(v)), ctrl, 0xF, 0xF, True))


def _swap(op, a, b):
    """``rocdl.permlane16_swap`` / ``permlane32_swap`` of the i32 ``a`` (first operand) and ``b``: both results."""
    st = llvm.StructType.get_literal([T.i32, T.i32])
    r = op(st, fx.as_ir_value(fx.Int32(a)), fx.as_ir_value(fx.Int32(b)), False, False)
    return fx.Int32(llvm.ExtractValueOp(T.i32, r, [0]).res), fx.Int32(llvm.ExtractValueOp(T.i32, r, [1]).res)


@functools.cache
def _send_mxfp8_for(world, epr, tn, nslot):
    """``send(d0, d1, d2, d3, src, tok, slot, do, f8, pools, nb, col, tx)``: the 8 bf16 columns ``nb * tn + col``
    (dwords ``d0..d3``) of inbox row ``slot`` of token ``tok`` of rank ``src``, where ``do``: with the uniform ``f8``
    as MXFP8 into its ``slots8`` (per 32 columns, four lanes of an output row's 32 per 256 columns, the e8m0 of
    ``ceil_pow2(amax / 448)``, 8 code bytes per lane, the e8m0 bytes of 128 columns from the first lane of 16; every
    lane takes part in the exchange), else as bf16 into its inbox."""
    lay = pool_layout(world, epr, nslot)
    s8 = lay["slots8"]

    @flyc.jit
    def send(d0, d1, d2, d3, src, tok, slot, do, f8, pools, nb, col, tx):
        f = []
        for dw in (d0, d1, d2, d3):
            f += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
        amax = fx.math.absf(f[0])
        for j in range_constexpr(1, 8):
            z = fx.math.absf(f[j])
            amax = (amax > z).select(amax, z)
        for ctrl in (0xB1, 0x4E):  # quad_perm [1, 0, 3, 2] / [2, 3, 0, 1]: the lane xor 1 / xor 2
            z = _dpp(amax.bitcast(fx.Int32), ctrl).bitcast(fx.Float32)
            amax = (amax > z).select(amax, z)
        e = _e8m0(amax)
        scale = (e << 23).bitcast(fx.Float32)
        cw = [_fp8(_fp8(fx.Int32(0), f[4 * q], f[4 * q + 1], scale, False), f[4 * q + 2], f[4 * q + 3], scale, True)
              for q in range_constexpr(2)]
        # row_shl 4 / 8 / 12: the first lane of 16 (the one that stores the word) reads lanes 4, 8, 12
        sw = ((e & 255) | ((_dpp(e, 0x104) & 255) << 8) | ((_dpp(e, 0x108) & 255) << 16)
              | ((_dpp(e, 0x10C) & 255) << 24))
        pool = _sel(pools, src)
        r8 = fx.Int64(tok) * TOPK + fx.Int64(slot)
        if do & f8:
            _store64_sys(pool + s8 + r8 * H + nb * tn + col,
                         (fx.Int64(fx.Uint32(cw[1])) << 32) | fx.Int64(fx.Uint32(cw[0])))
            if tx % 16 == 0:
                _store32_sys(pool + s8 + TM * TOPK * H + r8 * (H // 32) + (nb * tn + col) // 32, sw)
        if do & ~f8:
            _store128_sys(pool + lay["slots"] + ((fx.Int64(tok) * nslot + fx.Int64(slot)) * H + nb * tn + col) * 2,
                          Vec.from_elements([d0, d1, d2, d3], fx.Int32))

    return send


@functools.cache
def _gemm1_tile(*, world, epr, kw, pf, bm, ni, nbuf, nwv, hot=False, shared=False, fp8=False, early=False, a4=False,
                tid_lim=None, a4out=False):
    """The GEMM1 tile body ``tile(base, mb, ub, nb, expert, j0, js, cnt, multi, live, rx, rxs, meta, W, WS, Q, S, rows,
    ready)`` of block ``mb`` (16-row units from ``ub``; rows ``j0``, ``j0 + js``, .. of ``expert``'s route records,
    those below ``cnt`` valid, in the first ``live`` 16-row tiles), column tile ``nb`` (``base`` its LDS), and its
    columns per tile and LDS bytes. ``rx`` / ``rxs`` / ``meta``: addresses of
    the receive rows, scales and route records. ``nbuf`` > 0: the activation rows of the block stream through an
    ``nbuf``-stage LDS ring by async DMA (gathered by arena row, written in MFMA fragment order) and every wave
    reads them from there (``kw`` 1). ``nwv`` waves per workgroup (8: two waves per SIMD, ``bm`` >= 64). The stores
    are write-through and counted at ``ready``. ``shared``: a launch with the shared expert (``WS`` holds one more
    expert); ``fp8``: the shared expert's body (FP8 weights in slots ``expert``, ``expert + 1``; row ``j`` is row ``j``
    of ``rx`` / ``rxs``, no records); ``early``: it runs before the arrival wait (non-temporal weight loads: cached ones
    would evict what the wait prefetches); ``a4``: the receive rows are MXFP4 (``H / 2`` code bytes per row, the
    dispatch's ``a4``), a ring stage holds 64 bytes per row and K step, one 1 KB slot per 16-row tile in FP4 operand
    order (lane ``l16 + 16 q16`` holds K bytes ``[16 q16, 16 q16 + 16)`` of row ``l16``: one 16-byte read).
    ``a4out``: the epilogue writes MXFP4 rows (e8m0 of ``ceil_pow2(amax / 6)`` per 32 columns, e2m1 nearest even) in
    the FP4 operand order of ``_gemm2_tile(a4=True)``: per 16-row unit and 128-K step 1 KB (lane ``l16 + 16 q16``
    holds K ``[32 q16, 32 q16 + 32)`` of row ``l16``) in the first half of the unit's MXFP8 step stride."""
    assert kw in (1, 2, 4) and bm in (16, 32, 64, 128) and ni in (2, 4) and (nbuf == 0 or kw == 1 and bm >= 32)
    assert nwv == 4 or bm >= 64 and nbuf > 0 and kw == 1
    assert not a4 or nbuf > 0 and bm >= 64 and not fp8
    assert not a4out or kw == 1 and ni % 2 == 0 and not fp8
    nw = nwv // kw
    tn, kt, mr = nw * 16 * ni, KT1 // kw, bm // 16
    assert kt % 2 == 0 and I % tn == 0  # one weight-scale word covers two K steps
    sag = 4 if kt % 4 == 0 else 2  # K steps per activation-scale load
    nacc = mr * ni * 2
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    pitch = bm * (64 if a4 else 128)  # one ring stage: bm rows x one 128-K step
    sc_rounds = -(-(-(-(bm * (H // 32)) // 1024)) // nwv)  # DMA rounds of the block's scale tile (bm rows x 160 B)
    lds = max(4 * nacc * 64 * 16 if kw > 1 else 0, nbuf * pitch + (sc_rounds * nwv * 1024 if nbuf else 0), 16)
    arena = world * TM
    wst = 2048 if fp8 else 1024  # weight bytes per 16 columns and K step
    if tid_lim is None:  # (else the caller's: a launch with 128-row bodies next to these)
        tid_lim = SHARED_TILE_TID if fp8 else TILE_TID
    st_kw = {"cache_modifier": SC1}

    @flyc.jit
    def tile(base, mb, ub, nb, expert, j0, js, cnt, multi, live, rx, rxs, meta, W, WS, Q, S, rows, ready):
        tx = _tile_tid(bm, tid_lim)
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        def run(wcm, scm):
            col = nb * tn + nk * 16 * ni
            ar = buffer_ops.create_buffer_resource_from_addr(rx, num_records_bytes=arena * H)
            sr = buffer_ops.create_buffer_resource_from_addr(rxs, num_records_bytes=arena * (H // 32))
            mr_ = buffer_ops.create_buffer_resource_from_addr(meta, num_records_bytes=epr * arena * 8)
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=2 * I * H // (2 - int(fp8)),
                                                   base_byte_offset=fx.Int64(expert) * (2 * I * H // 2))
            ws = buffer_ops.create_buffer_resource(WS, max_size=False,
                                                   num_records_bytes=(epr + int(shared)) * I * (H // 16))
            qr = buffer_ops.create_buffer_resource(Q, max_size=False, num_records_bytes=rows * I)
            ss = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=rows * (I // 32))

            def row_arena(r):
                j = j0 + r * js
                ok = j < cnt
                if const_expr(fp8):
                    return ok.select(j, fx.Int32(arena))
                w0 = fx.Int32(buffer_ops.buffer_load(mr_, (expert * arena + j) * 2, vec_width=1, dtype=fx.Int32,
                                                     mask=ok, cache_modifier=SYS))
                return ok.select(w0 & 0xFFFFFF, fx.Int32(arena))

            if const_expr(not nbuf):
                tok = [row_arena(mi * 16 + l16) for mi in range_constexpr(mr)]
                ad = [(tok[mi] * H + kk * (kt * 128) + q16 * 16) // 4 for mi in range_constexpr(mr)]
                sd = [tok[mi] * (H // 32) // 4 + kk * kt for mi in range_constexpr(mr)]
            wd = [[(((col // 16 + j) * 2 + gu) * KT1 * wst + q16 * 256 + l16 * 16) // 4 + kk * kt * (wst // 4)
                   for gu in range_constexpr(2)] for j in range_constexpr(ni)]
            swd = [((expert * (I // 16) + col // 16 + j) * (KT1 // 2)) * 64 + q16 * 16 + l16 + kk * (kt // 2) * 64
                   for j in range_constexpr(ni)]
            if const_expr(nbuf and a4):
                # DMA slot d of a stage: row tile d; this wave issues d = wave + nwv j (bm 64: waves 0-3, one each)
                nsl = max(mr // nwv, 1)
                dma_src = [row_arena((wave + nwv * j) * 16 + l16) * (H // 2) + q16 * 16 for j in range_constexpr(nsl)]
                frag = lane * 16
                lanes = {}

                def k_lanes(k):  # bm >= ROW_SKIP: the bases of step k's fragment and scale reads
                    return _step_lanes(lanes, k, [base + frag, base + nbuf * pitch + l16 * (H // 32)])
            elif const_expr(nbuf):
                # DMA slot d of a stage: row tile d // 2, K half d % 2; this wave issues d = wave + nwv j
                dma_src = []
                for j in range_constexpr(2 * mr // nwv):
                    d = wave + nwv * j
                    # rows 8 d .. 8 d + 7, one full 128-B line each; lane slot x of row r holds 16-B chunk
                    # x ^ (r // 2 % 8), and the MFMA operand reads apply the same swizzle (no LDS bank conflicts)
                    r_d = d * 8 + lane // 8
                    t_d = row_arena(r_d)
                    dma_src.append(t_d * H + ((lane % 8) ^ (r_d // 2 % 8)) * 16)
                sw = l16 // 2 % 8
                frag_lo = l16 * 128 + (q16 ^ sw) * 16
                frag_hi = l16 * 128 + ((q16 + 4) ^ sw) * 16
                lanes = {}

                def k_lanes(k):  # bm >= ROW_SKIP: the bases of step k's fragment (low, high half) and scale reads
                    return _step_lanes(lanes, k, [base + frag_lo, base + frag_hi,
                                                  base + nbuf * pitch + l16 * (H // 32)])
            if const_expr(nbuf):
                # scale tile DMA: lane chunk n = (nwv q + wave) * 64 + lane of 16 B, row n // 10 (rows past the tile
                # read a valid row and land in the padding)
                sc_src = []
                for q in range_constexpr(sc_rounds):
                    n = (wave + nwv * q) * 64 + lane
                    r = n // (H // 32 // 16)
                    r = (r < bm).select(r, fx.Int32(bm - 1))
                    t_r = row_arena(r)
                    sc_src.append(t_r * (H // 32) + (n % (H // 32 // 16)) * 16)

                def issue_a4(t):
                    if const_expr(bm >= ROW_SKIP):
                        dst = _vcopy(base + wave * 1024)
                        for j in range_constexpr(nsl):
                            _dma(ar, dst + (t % nbuf) * pitch + nwv * j * 1024, dma_src[j], t * 64)
                    else:
                        for j in range_constexpr(nsl):
                            _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 64)

                def issue(t):
                    if const_expr(a4):
                        if const_expr(mr < nwv):
                            if wave < mr:
                                issue_a4(t)
                        else:
                            issue_a4(t)
                    elif const_expr(bm >= ROW_SKIP):  # the stage's slots from a copy of the wave's base (_step_lanes)
                        dst = _vcopy(base + wave * 1024)
                        for j in range_constexpr(2 * mr // nwv):
                            _dma(ar, dst + (t % nbuf) * pitch + nwv * j * 1024, dma_src[j], t * 128)
                    else:
                        for j in range_constexpr(2 * mr // nwv):
                            _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 128)
                    if const_expr(t == 0):
                        for q in range_constexpr(sc_rounds):
                            _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, sc_src[q], 0)
                    fx.rocdl.asyncmark()

            sav = [None] * mr  # the activation scales of `sag` K steps: one load per row tile
            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_vec(k):
                if const_expr(nbuf):
                    aa = None
                else:
                    aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = None
                if const_expr(not nbuf):
                    if const_expr(k % sag == 0):
                        for mi in range_constexpr(mr):
                            sav[mi] = Vec(buffer_ops.buffer_load(sr, sd[mi], vec_width=sag, dtype=fx.Int32,
                                                                 soffset_bytes=k * 4))
                    sa = [(fx.Int32(sav[mi][k % sag]) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]
                bb = [[_wload(wr, wd[j][gu], k * wst, wcm, fp8)
                       for gu in range_constexpr(2)] for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [_kload(ws, swd[j], (k // 2) * 256, scm, 1) for j in range_constexpr(ni)]
                return aa, sa, bb, sbv[0]

            def lds_sa(k):
                if const_expr(bm >= ROW_SKIP):
                    sa = k_lanes(k)[-1]
                    return [(fx.Int32(llvm.load(T.i32, _lds_ptr(sa, mi * 16 * (H // 32) + k * 4), alignment=4))
                             >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + (mi * 16 + l16) * (H // 32) + k * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            def load_pieces(k):
                """The loads of ``load_vec(k)`` as callables, issued one by one between the MFMAs of a step."""
                bb = [[None] * 2 for _ in range(ni)]
                pcs = []
                for j in range_constexpr(ni):
                    for gu in range_constexpr(2):
                        def load_b(j=j, gu=gu):
                            bb[j][gu] = _wload(wr, wd[j][gu], k * wst, wcm, fp8)
                        pcs.append(load_b)
                if const_expr(k % 2 == 0):
                    def load_sb():
                        sbv[0] = [_kload(ws, swd[j], (k // 2) * 256, scm, 1) for j in range_constexpr(ni)]
                    pcs.append(load_sb)

                def finish():
                    return None, None, bb, sbv[0]

                return pcs, finish

            acc = [[[None] * 2 for _ in range(ni)] for _ in range(mr)]
            if const_expr(apipe):

                def lds_frag(k, mi):
                    if const_expr(a4):
                        st = (k % nbuf) * pitch + mi * 1024
                        if const_expr(bm >= ROW_SKIP):
                            return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(k_lanes(k)[0], st), alignment=16))
                        return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, st + frag), alignment=16))
                    if const_expr(bm >= ROW_SKIP):
                        lo, hi, _ = k_lanes(k)
                        off = (k % nbuf) * pitch + mi * 2048
                        return _lds_load8(lo, off, off, hi)
                    st = base + (k % nbuf) * pitch
                    return _lds_load8(st, mi * 2048 + frag_lo, mi * 2048 + frag_hi)

                for t in range_constexpr(nbuf - 1):
                    issue(t)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                issue(nbuf - 1)
                for k in range_constexpr(kt):
                    _, _, bb, sb = ring.pop(0)
                    sa = lds_sa(k)
                    pcs, finish = load_pieces(k + pf) if k + pf < kt else ([], None)
                    gap = max(1, (mr * ni * 2) // max(len(pcs), 1))  # MFMAs between two of the next step's loads
                    n_mfma = 0
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS (every wave is done reading step k - 1's)
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < kt):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(k + nbuf < kt):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            for gu in range_constexpr(2):
                                if len(pcs) > 0 and n_mfma % gap == 0:  # the next step's loads, spread over the MFMAs
                                    pcs.pop(0)()
                                n_mfma += 1
                                acc[mi][j][gu] = _mfma(bb[j][gu], cur, acc[mi][j][gu], sb[j], sa[mi],
                                                       (k % 2) * 2 + gu, w_first=True, live=live, tile=mi, bm=bm,
                                                       w8=fp8, a4=a4, vgpr=_pin_at(bm, (mi * ni + j) * 2 + gu))
                    for _ in range_constexpr(len(pcs)):
                        pcs.pop(0)()
                    if finish is not None:
                        ring.append(finish())
            else:
                if const_expr(nbuf):
                    for t in range_constexpr(nbuf - 1):
                        issue(t)
                ring = [load_vec(k) for k in range_constexpr(pf)]
                for k in range_constexpr(kt):
                    if const_expr(nbuf):
                        fx.rocdl.wait_asyncmark(min(nbuf - 2, kt - 1 - k))
                        fx.gpu.barrier()
                    if const_expr(k + pf < kt):
                        ring.append(load_vec(k + pf))
                    aa, sa, bb, sb = ring.pop(0)
                    if const_expr(nbuf):
                        sa = lds_sa(k)
                        st = base + (k % nbuf) * pitch
                        aa = [_lds_load8(st, mi * 2048 + frag_lo, mi * 2048 + frag_hi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < kt):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            for gu in range_constexpr(2):
                                acc[mi][j][gu] = _mfma(bb[j][gu], aa[mi], acc[mi][j][gu], sb[j], sa[mi],
                                                       (k % 2) * 2 + gu, w_first=True, live=live, tile=mi, bm=bm,
                                                       w8=fp8, vgpr=_pin_at(bm, (mi * ni + j) * 2 + gu))
            flat = _hold([acc[mi][j][gu] for mi in range(mr) for j in range(ni) for gu in range(2)])
            if const_expr(kw > 1):
                for j in range_constexpr(nacc):
                    llvm.StoreOp(_raw(flat[j]), _lds_ptr(base, ((wave * nacc + j) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            if kk == 0:
                vals = [Vec(v) for v in flat]
                for k in range_constexpr(1, kw):
                    for j in range_constexpr(nacc):
                        other = Vec(llvm.load(T.vec(4, T.f32), _lds_ptr(
                            base, (((nk + k * nw) * nacc + j) * 64 + lane) * 16), alignment=16))
                        vals[j] = vals[j] + other
                etx = _tile_tid(bm, tid_lim)  # lane offsets of the epilogue, not held over the K loop
                el16, eq16 = etx % 16, etx % 64 // 16
                ecol = nb * tn + etx // 64 % nw * 16 * ni
                for mi in range_constexpr(mr):
                    rblk = ub + mi
                    row_ok = (j0 + (mi * 16 + el16) * js) < cnt
                    for g in range_constexpr(ni // 2):
                        y = [[_clamp_silu_mul(fx.Float32(vals[mi * ni * 2 + (2 * g + t) * 2][v]),
                                              fx.Float32(vals[mi * ni * 2 + (2 * g + t) * 2 + 1][v]))
                              for v in range_constexpr(4)] for t in range_constexpr(2)]
                        amax = fx.math.absf(y[0][0])
                        for t in range_constexpr(2):
                            for v in range_constexpr(4):
                                z = fx.math.absf(y[t][v])
                                amax = _fminmax(amax, z, True)
                        for sh in range_constexpr(2):
                            z = amax.shuffle_xor(16 << sh, 64)
                            amax = _fminmax(amax, z, True)
                        if const_expr(a4out):
                            # the 32 columns of the pair are K [32 q, 32 q + 32) of one FP4 operand lane slot (16 B):
                            # lane eq16 holds 4 columns (2 bytes) of each tile t; lanes eq16, eq16 ^ 1 swap halves
                            # so that each lane stores one dword: eq16 0 / 2 the first tile's bytes 0-3 / 4-7, 1 / 3
                            # the second tile's
                            e = _e8m0(amax, 1.0 / 6.0)
                            scale = (e << 23).bitcast(fx.Float32)
                            pk = [_fp4x2(_fp4x2(fx.Int32(0), y[t][0], y[t][1], scale, 0), y[t][2], y[t][3], scale, 1)
                                  for t in range_constexpr(2)]
                            own = (pk[0] & 0xFFFF) | (pk[1] << 16)
                            other = own.shuffle_xor(16, 64)
                            odd = (eq16 % 2) == 1
                            word = odd.select((other.shrui(fx.Int32(16))) | (own & fx.Int32(-65536)),
                                              (own & 0xFFFF) | (other << 16))
                            c16 = ecol // 16 + 2 * g  # the pair's first 16-column tile (even)
                            off = (rblk * (KT2 * 2048) + (c16 // 8) * 1024 + ((c16 % 8) // 2 * 16 + el16) * 16
                                   + ((eq16 % 2) * 2 + eq16 // 2) * 4)
                            buffer_ops.buffer_store(word, qr, off // 4, mask=row_ok, **st_kw)
                        else:
                            e = _e8m0(amax)
                            scale = (e << 23).bitcast(fx.Float32)
                            for t in range_constexpr(2):
                                pk = _fp8(fx.Int32(0), y[t][0], y[t][1], scale, False)
                                pk = _fp8(pk, y[t][2], y[t][3], scale, True)
                                c16 = ecol // 16 + 2 * g + t  # 16-column tile
                                off = (rblk * (KT2 * 2048) + (c16 // 8) * 2048 + ((c16 % 8) // 4) * 1024
                                       + ((c16 % 4) * 16 + el16) * 16 + eq16 * 4)
                                buffer_ops.buffer_store(pk, qr, off // 4, mask=row_ok, **st_kw)
                        sg = ecol // 32 + g
                        s_off = rblk * (KT2 * 64) + (sg // 4) * 64 + el16 * 4 + sg % 4
                        buffer_ops.buffer_store(e.to(fx.Int8), ss, s_off,
                                                offset_is_bytes=True, mask=row_ok & (eq16 == 0), **st_kw)

        if const_expr(fp8):
            run(W_CM if early else WHOT_CM, WSHOT_CM)
        elif const_expr(hot):
            if multi:
                run(WHOT_CM, WSHOT_CM)
            else:
                run(W_CM, WS_CM if bm >= WS_NT_BM else WSHOT_CM)
        else:
            run(W_CM, WS_CM if bm >= WS_NT_BM else WSHOT_CM)
        _signal(ready + fx.Int64(mb) * READY_STRIDE)

    return tile, tn, lds


@functools.cache
def _gemm2_tile(*, world, epr, tn, bm, pf, nbuf, signal, hot, nwv, shared=False, fp8=False, nslot=TOPK, retfp8=False,
                tid_lim=None, a4=False, dret=False, reg_epi=False):
    """The GEMM2 tile body ``tile(base, mb, ub, nb, expert, j0, js, cnt, multi, live, meta, Q, QS, W, WS, pools, rows,
    ready, done, nblk, ctls, me, plan)`` of block ``mb`` (as in ``_gemm1_tile``) and column tile ``nb``, and its LDS
    bytes. ``signal`` = GEMM1's tiles per block: the tile waits for them at ``ready`` after its weight loads are in
    flight.
    The route-weighted bf16 rows go through an LDS tile to 16-byte write-through stores of whole rows into row
    ``slot`` of token ``token`` in the combine inbox of the row's source rank (``pools`` the ranks' pool addresses).
    ``multi``: the expert has several blocks (``hot``: its weights are read from the cache). ``nwv`` waves per
    workgroup (8: two waves per SIMD, ``bm`` >= 64, ``tn`` 256). ``shared``: a launch with the shared expert (``WS``
    holds one more expert); ``nslot``: inbox rows per token; ``fp8``: the shared expert's body (FP8 weights in slots
    ``expert``, ``expert + 1``; row ``j`` is the rank's token ``j`` with weight 1, returned to inbox row ``TOPK`` of
    the own pool). ``retfp8``: the rows go to the MXFP8 inbox (``_send_mxfp8_for``) when every rank's call returns
    MXFP8 (the flag at ``RET_LDS`` of the plan region ``plan``). ``a4``: the activation rows are MXFP4 (GEMM1's
    ``a4out``): FP4 x FP4 MFMAs, a ring stage holds 64 bytes per row and K step, one 1 KB slot per 16-row tile.
    ``dret`` (``DRET_BM``, with ``retfp8``): the tile does not wait for its stores; it leaves itself pending in the
    words at ``plan + PLAN_BYTES`` (``_retire_pending_for``), and first retires the pending tile after its K loop.
    ``reg_epi`` (with ``retfp8``): the rows are quantized from the accumulators (a lane holds 4 consecutive columns of
    a row per 16-column tile, a wave the 32 columns of one e8m0 group) and leave through a code tile (module
    docstring)."""
    assert tn in (128, 256, 512) and bm in (16, 32, 64, 128) and H % tn == 0 and (nbuf == 0 or bm >= 32)
    assert not retfp8 or (not fp8 and tn == 256 and nwv == 8)
    assert not dret or retfp8
    assert not reg_epi or retfp8
    assert nwv == 4 and tn <= 256 or bm >= 64 and nbuf > 0 and tn >= 256
    assert not a4 or nbuf > 0 and bm >= 64 and not fp8
    ni, mr = tn // (16 * nwv), bm // 16
    tpr = tn // 8  # threads of an output row, 16 bytes each
    rpp = 64 * nwv // tpr  # rows per store pass
    pitch = bm * (64 if a4 else 128)
    sc_bytes = (bm * (I // 32) + 1023) // 1024 * 1024  # the block's activation scale tile, staged in LDS
    row_b = tn * 2 + 16  # bytes per row of the bf16 output tile: the pad rotates the 16 rows of a store over the banks
    lds = max(nbuf * pitch + (sc_bytes if nbuf else 0), bm * row_b, 16)
    apipe = nbuf > 0 and bm >= 32  # the MFMAs of one row tile run under the LDS read of the next
    sc_off = nbuf * pitch + (sc_bytes if nbuf else 0)
    cqs = tn + 16  # bytes per row of the code tile
    if reg_epi:  # the code (or bf16) tile and the e8m0 bytes above the ring and the activation scales
        lds = max(lds, sc_off + max(bm * row_b, bm * cqs + bm * 8))
    arena = world * TM
    slots_off = pool_layout(world, epr)["slots"]
    wst = 2048 if fp8 else 1024  # weight bytes per 16 columns and K step
    if tid_lim is None:
        tid_lim = SHARED_TILE_TID if fp8 else TILE_TID
    retire = _retire_fin_for(world)
    if retfp8:
        send = _send_mxfp8_for(world, epr, tn, nslot)

    @flyc.jit
    def tile(base, mb, ub, nb, expert, j0, js, cnt, multi, live, meta, A, AS, W, WS, pools, rows, ready, done, nblk,
             ctls, me, plan):
        tx = _tile_tid(bm, tid_lim)
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16

        def run(wcm, scm):
            ar = buffer_ops.create_buffer_resource(A, max_size=False, num_records_bytes=rows * I)
            sr = buffer_ops.create_buffer_resource(AS, max_size=False, num_records_bytes=rows * (I // 32))
            wr = buffer_ops.create_buffer_resource(W, max_size=False, num_records_bytes=H * I // (2 - int(fp8)),
                                                   base_byte_offset=fx.Int64(expert) * (H * I // 2))
            sw = buffer_ops.create_buffer_resource(WS, max_size=False,
                                                   num_records_bytes=(epr + int(shared)) * H * (I // 32))
            mr_ = buffer_ops.create_buffer_resource_from_addr(meta, num_records_bytes=epr * arena * 8)
            ad = [((ub + mi) * (KT2 * 2048) + lane * 16) // 4 for mi in range_constexpr(mr)]
            sd = [(ub + mi) * (KT2 * 16) + l16 for mi in range_constexpr(mr)]
            wd = [((nb * (tn // 16) + wave * ni + j) * KT2 * wst + q16 * 256 + l16 * 16) // 4
                  for j in range_constexpr(ni)]
            swd = [((expert * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * (KT2 // 2)) * 64 + q16 * 16 + l16
                   for j in range_constexpr(ni)]
            if const_expr(nbuf):
                if const_expr(a4):
                    # DMA slot d of a stage: row tile d (1 KB); this wave issues d = wave + nwv j (bm 64: waves 0-3)
                    nsl = max(mr // nwv, 1)
                    dma_src = [(ub + wave + nwv * j) * (KT2 * 2048) + lane * 16 for j in range_constexpr(nsl)]
                else:
                    # DMA slot d of a stage: row tile d // 2, half d % 2; this wave issues d = wave + nwv j
                    dma_src = [((ub + (wave + nwv * j) // 2) * (KT2 * 2048) + ((wave + nwv * j) % 2) * 1024
                                + lane * 16) for j in range_constexpr(2 * mr // nwv)]
                lanes = {}

                def k_lanes(k):  # bm >= ROW_SKIP: the bases of step k's fragment and scale reads
                    return _step_lanes(lanes, k, [base + lane * 16, base + nbuf * pitch + l16 * 4])

                def issue_a4(t):
                    if const_expr(bm >= ROW_SKIP):
                        dst = _vcopy(base + wave * 1024)
                        for j in range_constexpr(nsl):
                            _dma(ar, dst + (t % nbuf) * pitch + nwv * j * 1024, dma_src[j], t * 1024)
                    else:
                        for j in range_constexpr(nsl):
                            _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 1024)

                def issue(t):
                    if const_expr(a4):
                        if const_expr(mr < nwv):
                            if wave < mr:
                                issue_a4(t)
                        else:
                            issue_a4(t)
                    elif const_expr(bm >= ROW_SKIP):  # the stage's slots from a copy of the wave's base (_step_lanes)
                        dst = _vcopy(base + wave * 1024)
                        for j in range_constexpr(2 * mr // nwv):
                            _dma(ar, dst + (t % nbuf) * pitch + nwv * j * 1024, dma_src[j], t * 2048)
                    else:
                        for j in range_constexpr(2 * mr // nwv):
                            _dma(ar, base + (t % nbuf) * pitch + (wave + nwv * j) * 1024, dma_src[j], t * 2048)
                    if const_expr(t == 0):
                        for q in range_constexpr((sc_bytes // 1024 + nwv - 1) // nwv):
                            if const_expr((q + 1) * nwv <= sc_bytes // 1024):
                                _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                     ub * 16 * (I // 32) + (q * nwv + wave) * 1024)
                            else:
                                if wave < sc_bytes // 1024 - q * nwv:
                                    _dma(sr, base + nbuf * pitch + (q * nwv + wave) * 1024, lane * 16,
                                         ub * 16 * (I // 32) + (q * nwv + wave) * 1024)
                    fx.rocdl.asyncmark()

            sbv = [None]  # the weight scales of 2 K steps: one load per column tile

            def load_w(k):
                bb = [_wload(wr, wd[j], k * wst, wcm, fp8) for j in range_constexpr(ni)]
                if const_expr(k % 2 == 0):
                    sbv[0] = [_kload(sw, swd[j], (k // 2) * 256, scm, 1) for j in range_constexpr(ni)]
                return bb, sbv[0]

            def load_a(k):
                if const_expr(nbuf):
                    return None, None
                aa = [_load8(ar, ad[mi], k * 2048, 1024) for mi in range_constexpr(mr)]
                sa = [(fx.Int32(buffer_ops.buffer_load(sr, sd[mi], vec_width=1, dtype=fx.Int32,
                                                       soffset_bytes=k * 64)) >> (q16 * 8)) & 255
                      for mi in range_constexpr(mr)]
                return aa, sa

            def lds_sa(k):
                if const_expr(bm >= ROW_SKIP):
                    sa = k_lanes(k)[1]
                    return [(fx.Int32(llvm.load(T.i32, _lds_ptr(sa, (mi * KT2 + k) * 64), alignment=4)) >> (q16 * 8))
                            & 255 for mi in range_constexpr(mr)]
                return [(fx.Int32(llvm.load(T.i32, _lds_ptr(base, nbuf * pitch + ((mi * KT2 + k) * 16 + l16) * 4),
                                            alignment=4)) >> (q16 * 8)) & 255 for mi in range_constexpr(mr)]

            acc = [[None] * ni for _ in range(mr)]

            def meta_word(row, which):
                j = j0 + row * js
                if const_expr(fp8):
                    return (me * TM + j) | (TOPK << 24) if which == 0 else fx.Int32(0x3F800000)  # own row, weight 1
                return fx.Int32(buffer_ops.buffer_load(mr_, (expert * arena + j) * 2 + which, vec_width=1,
                                                       dtype=fx.Int32, mask=j < cnt, cache_modifier=SYS))

            epi_w = [meta_word(mi * 16 + l16, 1).bitcast(fx.Float32) for mi in range_constexpr(mr)]
            epi_q = [meta_word(p * 32 + tx // 16, 0) for p in range_constexpr(bm // 32)] if const_expr(reg_epi) else []
            epi_dst = []
            for rr in range_constexpr(0 if reg_epi else bm // rpp):
                row = rr * rpp + tx // tpr
                ok = (j0 + row * js) < cnt
                w0 = meta_word(row, 0)
                if const_expr(retfp8):
                    epi_dst.append((ok, w0))
                else:
                    token_row, slot = w0 & 0xFFFFFF, w0.shrui(fx.Int32(24))
                    src = ok.select(token_row // TM, fx.Int32(0))
                    epi_dst.append((ok, _sel(pools, src) + slots_off
                                    + ((fx.Int64(token_row % TM) * nslot + fx.Int64(slot)) * H) * 2))
            counter = ready + fx.Int64(mb) * READY_STRIDE
            if const_expr(dret):  # the workgroup's previous routed GEMM2 tile, if its stores are pending
                pend = plan + PLAN_BYTES
                pnp = _plan_u(pend, 0)
                pmb = _plan_u(pend, 4)
            got = _poll(counter)
            wring = [load_w(k) for k in range_constexpr(pf)]
            _await(counter, signal, got)
            if const_expr(nbuf):
                for t in range_constexpr(nbuf - 1):
                    issue(t)
            aring = [load_a(k) for k in range_constexpr(pf)]

            def lds_frag(k, mi):
                if const_expr(a4):  # one 16-byte read: the FP4 operand
                    off = (k % nbuf) * pitch + mi * 1024
                    if const_expr(bm >= ROW_SKIP):
                        return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(k_lanes(k)[0], off), alignment=16))
                    return Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, off + lane * 16), alignment=16))
                if const_expr(bm >= ROW_SKIP):
                    off = (k % nbuf) * pitch + mi * 2048
                    return _lds_load8(k_lanes(k)[0], off, off + 1024)
                st = base + (k % nbuf) * pitch
                return _lds_load8(st, (mi * 2) * 1024 + lane * 16, (mi * 2 + 1) * 1024 + lane * 16)

            if const_expr(apipe):
                fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1))
                fx.gpu.barrier()
                nxt = lds_frag(0, 0)
                issue(nbuf - 1)
            for k in range_constexpr(KT2):
                if const_expr(nbuf and not apipe):
                    fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 1 - k))
                    fx.gpu.barrier()
                if const_expr(k + pf < KT2):
                    wring.append(load_w(k + pf))
                    aring.append(load_a(k + pf))
                bb, sb = wring.pop(0)
                aa, sa = aring.pop(0)
                if const_expr(nbuf):
                    sa = lds_sa(k)
                if const_expr(apipe):
                    for mi in range_constexpr(mr):
                        cur = nxt
                        # the next row tile's fragment is read while this one's MFMAs run; the last one reads step
                        # k + 1's first, once its stage is in LDS
                        if const_expr(mi + 1 < mr):
                            nxt = lds_frag(k, mi + 1)
                        elif const_expr(k + 1 < KT2):
                            fx.rocdl.wait_asyncmark(min(nbuf - 2, KT2 - 2 - k))
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.gpu.barrier()
                            nxt = lds_frag(k + 1, 0)
                            if const_expr(k + nbuf < KT2):
                                issue(k + nbuf)
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], cur, acc[mi][j], sb[j], sa[mi], (k % 2) * 2 + j % 2,
                                               w_first=True, live=live, tile=mi, bm=bm, w8=fp8, a4=a4,
                                               vgpr=_pin_at(bm, mi * ni + j))
                else:
                    if const_expr(nbuf):
                        aa = [lds_frag(k, mi) for mi in range_constexpr(mr)]
                        if const_expr(k + nbuf - 1 < KT2):
                            issue(k + nbuf - 1)
                    for mi in range_constexpr(mr):
                        for j in range_constexpr(ni):
                            acc[mi][j] = _mfma(bb[j], aa[mi], acc[mi][j], sb[j], sa[mi],
                                               (k % 2) * 2 + j % 2, w_first=True, live=live, tile=mi, bm=bm,
                                               w8=fp8, vgpr=_pin_at(bm, mi * ni + j))
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            if const_expr(dret):  # the pending tile's stores (this K loop's load waits covered them)
                fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            if const_expr(dret):
                if pnp > 0:
                    retire(ready + fx.Int64(pmb) * READY_STRIDE, H // tn, done, nblk, ctls, me)
            if const_expr(reg_epi):
                s8 = pool_layout(world, epr, nslot)["slots8"]
                all8 = _plan_u(plan, RET_LDS) == 1
                cq, e8 = base + sc_off, base + sc_off + bm * cqs
                dws = []
                for mi in range_constexpr(mr):
                    weight = epi_w[mi]
                    d = []
                    for j in range_constexpr(2):
                        v = Vec(flat[mi * ni + j])
                        lo = Vec.from_elements([v[0] * weight, v[1] * weight], fx.Float32).to(fx.BFloat16)
                        hi = Vec.from_elements([v[2] * weight, v[3] * weight], fx.Float32).to(fx.BFloat16)
                        d += [lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]]
                    dws.append(d)
                for mi in range_constexpr(mr):
                    row = mi * 16 + l16
                    if all8:
                        f = []
                        for dw in dws[mi]:
                            f += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
                        amax = fx.math.absf(f[0])
                        for q in range_constexpr(1, 8):
                            z = fx.math.absf(f[q])
                            amax = (amax > z).select(amax, z)
                        for op in (rocdl.permlane16_swap, rocdl.permlane32_swap):  # lanes l ^ 16, then l ^ 32
                            a, b = _swap(op, amax.bitcast(fx.Int32), amax.bitcast(fx.Int32))
                            a, b = a.bitcast(fx.Float32), b.bitcast(fx.Float32)
                            amax = (a > b).select(a, b)
                        e = _e8m0(amax)
                        scale = (e << 23).bitcast(fx.Float32)
                        d0 = _fp8(_fp8(fx.Int32(0), f[0], f[1], scale, False), f[2], f[3], scale, True)
                        d1 = _fp8(_fp8(fx.Int32(0), f[4], f[5], scale, False), f[6], f[7], scale, True)
                        # lane group q then holds columns (q % 2) * 16 + (q // 2) * 8 .. + 8 of the wave's 32
                        c0, c1 = _swap(rocdl.permlane16_swap, d0, d1)
                        llvm.StoreOp(_raw(Vec.from_elements([c0, c1], fx.Int32)),
                                     _lds_ptr(cq, row * cqs + wave * 32 + (q16 % 2) * 16 + (q16 // 2) * 8), alignment=8)
                        # every lane of the row holds e: the 4 lanes write the same byte
                        llvm.StoreOp(arith.TruncIOp(ir.IntegerType.get_signless(8), _raw(e)).result,
                                     _lds_ptr(e8, row * 8 + wave), alignment=1)
                    else:  # some rank returns bf16: the bf16 tile
                        for j in range_constexpr(2):
                            llvm.StoreOp(_raw(Vec.from_elements([dws[mi][2 * j], dws[mi][2 * j + 1]], fx.Int32)),
                                         _lds_ptr(cq, row * row_b + (wave * 32 + j * 16 + q16 * 4) * 2), alignment=8)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                c16 = tx % 16
                for p in range_constexpr(bm // 32):
                    row = p * 32 + tx // 16
                    w0 = epi_q[p]
                    ok = (j0 + row * js) < cnt
                    tr = w0 & 0xFFFFFF
                    pool = _sel(pools, ok.select(tr // TM, fx.Int32(0)))
                    slot = fx.Int64(w0.shrui(fx.Int32(24)))
                    if all8:
                        r8 = fx.Int64(tr % TM) * TOPK + slot
                        v = llvm.load(T.vec(4, T.i32), _lds_ptr(cq, row * cqs + c16 * 16), alignment=16)
                        if ok:
                            _store128_sys(pool + s8 + r8 * H + nb * tn + c16 * 16, v)
                        if ok & (c16 == 0):  # the row's 8 e8m0 bytes in one store
                            ev = llvm.load(T.i64, _lds_ptr(e8, row * 8), alignment=8)
                            _store64_sys(pool + s8 + TM * TOPK * H + r8 * (H // 32) + nb * (tn // 32), fx.Int64(ev))
                    else:
                        rb = pool + slots_off + ((fx.Int64(tr % TM) * nslot + slot) * H + nb * tn + c16 * 16) * 2
                        for h in range_constexpr(2):
                            v = llvm.load(T.vec(4, T.i32), _lds_ptr(cq, row * row_b + c16 * 32 + h * 16), alignment=16)
                            if ok:
                                _store128_sys(rb + h * 16, v)
            else:
                for mi in range_constexpr(mr):
                    weight = epi_w[mi]
                    for j in range_constexpr(ni):
                        v = Vec(flat[mi * ni + j])
                        lo = Vec.from_elements([v[0] * weight, v[1] * weight], fx.Float32).to(fx.BFloat16)
                        hi = Vec.from_elements([v[2] * weight, v[3] * weight], fx.Float32).to(fx.BFloat16)
                        col = wave * (16 * ni) + j * 16 + q16 * 4
                        pair = Vec.from_elements([lo.bitcast(fx.Int32)[0], hi.bitcast(fx.Int32)[0]], fx.Int32)
                        llvm.StoreOp(_raw(pair), _lds_ptr(base, (mi * 16 + l16) * row_b + col * 2), alignment=8)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                if const_expr(retfp8):
                    all8 = _plan_u(plan, RET_LDS) == 1
                for rr in range_constexpr(bm // rpp):
                    row = rr * rpp + tx // tpr
                    col = tx % tpr * 8
                    if const_expr(retfp8):
                        ok, w0 = epi_dst[rr]
                        tr = w0 & 0xFFFFFF
                        src = ok.select(tr // TM, fx.Int32(0))
                        v = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16))
                        send(fx.Int32(v[0]), fx.Int32(v[1]), fx.Int32(v[2]), fx.Int32(v[3]), src, tr % TM,
                             w0.shrui(fx.Int32(24)), ok, all8, pools, nb, col, tx)
                    else:
                        ok, dst = epi_dst[rr]
                        v = llvm.load(T.vec(4, T.i32), _lds_ptr(base, row * row_b + col * 2), alignment=16)
                        if ok:
                            _store128_sys(dst + (nb * tn + col) * 2, v)
            if const_expr(dret):  # pending until the next routed GEMM2 tile or a flush retires it
                if fx.thread_idx.x == 0:
                    llvm.StoreOp(_raw(fx.Int32(1)), _lds_ptr(pend, 0), alignment=4)
                    llvm.StoreOp(_raw(fx.Int32(mb)), _lds_ptr(pend, 4), alignment=4)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
            else:
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.gpu.barrier()
                retire(counter, H // tn, done, nblk, ctls, me)

        # an expert with several blocks reads its weights once per block: cached loads let concurrent blocks
        # share them in L2, a lone block streams them non-temporally
        if const_expr(fp8):
            run(WHOT_CM, WSHOT_CM)
        elif const_expr(hot):
            if multi:
                run(WHOT_CM, WSHOT_CM)
            else:
                run(W_CM, WS_CM if bm >= WS_NT_BM else WSHOT_CM)
        else:
            run(W_CM, WS_CM if bm >= WS_NT_BM else WSHOT_CM)

    return tile, lds


REDUCE_SPLIT = 4  # workgroups per token in the combine: one 8-column chunk per thread, 160 threads


@functools.cache
def _reduce_tile(*, world, epr, nslot=TOPK, shared=False):
    """The combine body ``tile(token, split, TID, slots, OUT, m)``: columns ``split * 1280`` .. of the bf16 inbox rows
    of ``token`` summed in slot order in FP32 and rounded once to ``OUT[token]``; a slot whose expert id is outside
    [0, epr * world) counts as zero. ``nslot``: inbox rows per token; ``shared``: the shared expert's inbox row ``TOPK``
    is always added, last."""
    cols = 8  # bf16 per thread
    per = H // cols // REDUCE_SPLIT  # chunks per split
    nsum = TOPK + int(shared)

    @flyc.jit
    def tile(token, split, TID, slots, OUT, m):
        tx = fx.thread_idx.x
        sr = buffer_ops.create_buffer_resource_from_addr(slots, num_records_bytes=TM * nslot * H * 2)
        outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
        c = split * per + tx
        ok = tx < per
        raw = []
        for s in range_constexpr(nsum):
            msk = ok
            if const_expr(s < TOPK):
                e_s = fx.Int32(TID[token * TOPK + s])
                routed = (e_s >= 0) & (e_s < epr * world)
                msk = ok & routed
            raw.append(Vec(buffer_ops.buffer_load(sr, ((token * nslot + s) * H + c * cols) // 2, vec_width=4,
                                                  dtype=fx.Int32, mask=msk, cache_modifier=SYS)))
        acc = [None] * cols
        for s in range_constexpr(nsum):
            for j in range_constexpr(cols // 2):
                dw = fx.Int32(raw[s][j])
                halves = ((dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32))
                for h, v in enumerate(halves):
                    acc[j * 2 + h] = v if s == 0 else acc[j * 2 + h] + v
        packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]
                  for j in range_constexpr(cols // 2)]
        buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, (token * H + c * cols) // 2, mask=ok)

    return tile


@functools.cache
def _reduce_wide(*, world, epr, nt, nw, nslot=TOPK, shared=False, retfp8=False):
    """The combine of all tokens ``run(bid, TID, slots, OUT, m, plan)`` spread over every thread of the launch (8-wave
    tiers): the same sums as ``_reduce_tile`` (slot order, FP32, one rounding), one 8-column chunk per thread and pass,
    its inbox loads in flight before the sum, a wave's 64 chunks in one token. ``retfp8``: when every rank's call
    returns MXFP8 (the flag at ``RET_LDS`` of the plan region ``plan``) the routed slots are read from the MXFP8 inbox
    and scaled."""
    cols = 8
    cpt = H // cols  # chunks per token, a multiple of 64
    step = nw * nt
    nsum = TOPK + int(shared)

    @flyc.jit
    def run(bid, TID, slots, OUT, m, plan):
        tx = fx.thread_idx.x
        sr = buffer_ops.create_buffer_resource_from_addr(slots, num_records_bytes=TM * nslot * H * 2)
        outr = buffer_ops.create_buffer_resource(OUT, max_size=False, num_records_bytes=m * H * 2)
        total = m * cpt
        if const_expr(retfp8):
            all8 = _plan_u(plan, RET_LDS) == 1
            s8r = buffer_ops.create_buffer_resource_from_addr(
                slots + (pool_layout(world, epr, nslot)["slots8"] - pool_layout(world, epr, nslot)["slots"]),
                num_records_bytes=TM * TOPK * (H + H // 32))
        passes = (total + (step - 1)) // step
        for it in range(fx.Int32(0), passes, fx.Int32(1)):
            c = it * step + bid * nt + tx
            ok = c < total
            c = ok.select(c, fx.Int32(0))
            token = c // cpt
            raw = []
            for s in range_constexpr(nsum):
                msk = ok
                if const_expr(s < TOPK):
                    e_s = fx.Int32(TID[token * TOPK + s])
                    routed = (e_s >= 0) & (e_s < epr * world)
                    msk = ok & routed
                m8 = None
                if const_expr(retfp8 and s < TOPK):
                    cc = c - token * cpt
                    f8 = all8 & msk
                    m8 = (f8, Vec(buffer_ops.buffer_load(s8r, ((token * TOPK + s) * H + cc * cols) // 4, vec_width=2,
                                                         dtype=fx.Int32, mask=f8, cache_modifier=SYS)),
                          fx.Int32(buffer_ops.buffer_load(s8r, (TM * TOPK * H + (token * TOPK + s) * (H // 32)) // 4
                                                          + cc // 16, vec_width=1, dtype=fx.Int32, mask=f8,
                                                          cache_modifier=SYS)), cc)
                    msk = msk & ~f8
                raw.append((Vec(buffer_ops.buffer_load(
                    sr, ((token * nslot + s) * H + (c - token * cpt) * cols) // 2, vec_width=4, dtype=fx.Int32,
                    mask=msk, cache_modifier=SYS)), m8))
            acc = [None] * cols
            for s in range_constexpr(nsum):
                r16, m8 = raw[s]
                vals = []
                for j in range_constexpr(cols // 2):
                    dw = fx.Int32(r16[j])
                    vals += [(dw << 16).bitcast(fx.Float32), (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
                if const_expr(m8 is not None):
                    f8, c8, sc, cc = m8
                    scale = (((sc >> (((cc // 4) % 4) * 8)) & 255) << 23).bitcast(fx.Float32)
                    v8 = []
                    for q in range_constexpr(2):
                        for hi in (False, True):
                            v8 += _fp8x2_f32(fx.Int32(c8[q]), scale, hi)
                    vals = [f8.select(a8, a16) for a8, a16 in zip(v8, vals)]
                for j in range_constexpr(cols):
                    acc[j] = vals[j] if s == 0 else acc[j] + vals[j]
            packed = [Vec.from_elements([acc[2 * j], acc[2 * j + 1]], fx.Float32).to(fx.BFloat16)
                      .bitcast(fx.Int32)[0] for j in range_constexpr(cols // 2)]
            buffer_ops.buffer_store(Vec.from_elements(packed, fx.Int32), outr, c * (cols // 2), mask=ok)

    return run


def _udiv(a, b):
    """``a // b`` of non-negative i32 values as an unsigned division (no floor-division sign fix-ups)."""
    return fx.Int32(arith.divui(_raw(fx.Int32(a)), _raw(fx.Int32(b))))


def _udiv_small(a, b):
    """``a // b`` for 0 <= a < 2**20 and b >= 1 in f32, without correction steps: ``(a + 0.5) / b`` lies at least
    ``0.5 / b`` from an integer, and ``(a + 0.5) * rcp(b)`` is within ``a * 2**-22 / b`` of it."""
    fa = fx.Float32(arith.uitofp(T.f32, _raw(fx.Int32(a)))) + 0.5
    r = fx.Float32(fx.rocdl.rcp(T.f32, arith.uitofp(T.f32, _raw(fx.Int32(b)))))
    return fx.Int32(arith.fptoui(T.i32, _raw(fa * r)))


def _uniform(v):
    """An i32 value that is the same in every lane, in SGPRs."""
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _xcc_id():
    """The XCD (die) this wave runs on, the same in every lane."""
    return fx.Int32(llvm.InlineAsmOp(T.i32, [], "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID, 0, 4)", "=s",
                                     has_side_effects=True).result)


def _rt():
    """The 100 MHz constant clock (``s_memrealtime``), i64."""
    return fx.Int64(llvm.InlineAsmOp(T.i64, [], "s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s", has_side_effects=True).result)


@flyc.jit
def _trace(loc, bid, event):
    if const_expr(TRACE):
        if fx.thread_idx.x == 0:
            fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + event * 2) * 4, fx.Int64, 8), _rt())


def _plan_u(plan, off):
    """A word of the plan region of LDS, the same in every lane."""
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(T.i32, _lds_ptr(plan, off), alignment=4)))))


def _store32_sys(addr, value):
    fx.generic_store(_gptr(addr), fx.Int32(value), memory_order=fx.AtomicOrdering.Monotonic,
                     syncscope=fx.rocdl.SyncScope.OneAs)


# The plan region of LDS (PLAN_BYTES after the tile bodies' LDS), byte offsets:
#   0-255      per plan expert: its row count
#   256-511    per plan expert: the inclusive end of its blocks
#   512        the next work item (before the arrival wait: the first pop)
#   516        1 in the last workgroup to retire
#   520        1 in the dispatch workgroup that stores the arrival flags
#   528        ARRV
#   768-1023   NEXP (per-XCD queues)
#   1024-1279  PLAN_IDS (dispatch only)
#   1280-1535  ACKED (dispatch only)
#   1284       TAIL_LIM (per-XCD queues): in ACKED's space, written after the dispatch phase's last barrier
#   1536       RET_LDS (MXFP8 return)
PLAN_IDS = 1024  # byte offset of the dispatch's route ids in the plan region of LDS
PLAN_BYTES = 2048
RET_LDS = 1536  # byte offset in the plan region of LDS: 1 if every rank's call returns MXFP8 (CTL_RF8), else 0
ACKED = 1280  # byte offset in the plan region of LDS: per (token, route) the dispatch waves that saw its rows acked


@functools.cache
def _dispatch_phase(*, world, epr, nd, nt, quant_in, retfp8=False, a4=False, late_from=None):
    """The dispatch of workgroup ``bid`` (tokens ``bid * tc`` .. of ``tc = ceil(m / nd)``). The last wave claims a
    record slot on the owner of every route of the workgroup's tokens through a remote counter and writes the record
    there (its atomics do not hold up the others); the other waves send each token's fp8 row and e8m0 scales to
    the arena row ``me * TM + token`` of every distinct rank that owns one of its experts (a thread owns 16 columns,
    two threads one scale group, eight threads one scale word). The workgroup then adds 1 to the ``arrive`` word of
    every rank. ``retfp8``: workgroup 0 stores the call's ``_rf_tag`` into ``CTL_RF8`` of every rank first. ``a4``: the
    rows go out as MXFP4 (bf16 or dequantized MXFP8 values; per 32 columns the e8m0 of
    ``ceil_pow2(amax * fp32(1 / 6))``, e2m1 codes, nearest even), 8 code bytes per thread into an arena row of ``H / 2``
    bytes; workgroup 0 stores the call's ``_rf_tag`` into ``CTL_RF4`` of every rank first. ``late_from``: the token
    count from which a slot is claimed once its rows are acknowledged (``LATE_CLAIM``; above ``TM``: never)."""
    layout = pool_layout(world, epr)
    cb = 8 if a4 else 16  # code bytes per thread (16 columns)
    pw = nt - 64  # threads that send rows
    chunks = H // 16
    passes = (chunks + pw - 1) // pw
    max_tok = (TM + nd - 1) // nd
    assert max_tok * TOPK <= 64

    @flyc.jit
    def dispatch(base, bid, me, m, ep, par, X, XS, TID, TW, pools, ctls, loc):
        tx = fx.thread_idx.x
        ids_lds = base + PLAN_IDS
        tc = (m + (nd - 1)) // nd
        tok0 = bid * tc
        ntok = (m - tok0 < tc).select(m - tok0, tc)
        ntok = (ntok > 0).select(ntok, fx.Int32(0))
        tidr = buffer_ops.create_buffer_resource(TID, max_size=False, num_records_bytes=m * TOPK * 4)
        twr = buffer_ops.create_buffer_resource(TW, max_size=False, num_records_bytes=m * TOPK * 4)
        xr = buffer_ops.create_buffer_resource(X, max_size=False, num_records_bytes=m * (H * 2 if quant_in else H))
        if const_expr(not quant_in):
            xsr = buffer_ops.create_buffer_resource(XS, max_size=False, num_records_bytes=m * (H // 32))
        r = tx - pw
        tt, k = r // TOPK, r % TOPK
        ok = (tt < ntok) & (r < max_tok * TOPK)
        idx = (tok0 + tt) * TOPK + k
        eid = fx.Int32(0)
        wbits = fx.Int32(0)
        if tx >= pw:
            eid = fx.Int32(buffer_ops.buffer_load(tidr, idx, vec_width=1, dtype=fx.Int32, mask=ok))
            wbits = fx.Int32(buffer_ops.buffer_load(twr, idx, vec_width=1, dtype=fx.Int32, mask=ok))
            llvm.StoreOp(_raw(eid), _lds_ptr(ids_lds, r * 4), alignment=4)

        def load_row(token, live):
            res = []
            for p in range_constexpr(passes):
                c = tx + p * pw
                msk = live & (c < chunks)
                if const_expr(quant_in):
                    for h in range_constexpr(2):
                        res.append(Vec(buffer_ops.buffer_load(xr, (token * H + c * 16) // 2 + 4 * h, vec_width=4,
                                                              dtype=fx.Int32, mask=msk)))
                else:
                    res.append(Vec(buffer_ops.buffer_load(xr, (token * H + c * 16) // 4, vec_width=4, dtype=fx.Int32,
                                                          mask=msk)))
            return res

        per_row = 2 if quant_in else 1
        if const_expr(retfp8):
            if (bid == 0) & (tx < world):
                _store32_sys(_sel(ctls, tx) + (CTL_RF8 + 64 * me), _rf_tag(ep))
        if const_expr(a4):
            if (bid == 0) & (tx < world):
                _store32_sys(_sel(ctls, tx) + (CTL_RF4 + 64 * me), _rf_tag(ep))
        cur0 = load_row(tok0, (ntok > 0) & (tx < pw))
        late = m >= (LATE_CLAIM if late_from is None else late_from)
        if tx < 64:
            llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(base, ACKED + tx * 4), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        def claim_one():
            dest = eid // epr
            le = eid - dest * epr
            pos = _atomic_sys_add(_sel(ctls, dest) + (CTL_CNT + (par * 64 + le) * CNT_STRIDE), 1)
            rec = (fx.Int64(fx.Uint32(wbits)) << 32) | fx.Int64((me * TM + tok0 + tt) | (k << 24))
            _store64_sys(_sel(pools, dest) + layout["meta"] + (fx.Int64(le) * (world * TM) + fx.Int64(pos)) * 8, rec)

        if tx >= pw:
            if ok & (eid >= 0) & (eid < epr * world) & ~late:
                claim_one()
        if tx < pw:
            cur = cur0
            for i in range_constexpr(max_tok):
                token = tok0 + i
                nxt = load_row(token + 1, (ntok > i + 1) & (tx < pw)) if i + 1 < max_tok else None
                if i < ntok:
                    ids = [_uniform(fx.Int32(llvm.load(T.i32, _lds_ptr(ids_lds, (i * TOPK + kk) * 4), alignment=4)))
                           for kk in range_constexpr(TOPK)]
                    vld = [(ids[kk] >= 0) & (ids[kk] < epr * world) for kk in range_constexpr(TOPK)]
                    dst = [vld[kk].select(ids[kk] // epr, fx.Int32(0)) for kk in range_constexpr(TOPK)]
                    held = []
                    for p in range_constexpr(passes):
                        c = tx + p * pw
                        okc = c < chunks
                        if const_expr(quant_in or a4):
                            v = []
                            if const_expr(quant_in):
                                for h in range_constexpr(2):
                                    for j in range_constexpr(4):
                                        dw = fx.Int32(cur[p * per_row + h][j])
                                        v += [(dw << 16).bitcast(fx.Float32),
                                              (dw & fx.Int32(-65536)).bitcast(fx.Float32)]
                            else:
                                # a4, MXFP8 rows: the codes times the e8m0 of their 32 columns (byte c / 2 % 4 of the
                                # scale word of 128 columns)
                                win = fx.Int32(buffer_ops.buffer_load(xsr, token * (H // 128) + c // 8, vec_width=1,
                                                                      dtype=fx.Int32, mask=okc))
                                sin = (((win >> ((c // 2 % 4) * 8)) & 255) << 23).bitcast(fx.Float32)
                                for j in range_constexpr(4):
                                    for hi in (False, True):
                                        v += _fp8x2_f32(fx.Int32(cur[p][j]), sin, hi)
                            amax = fx.math.absf(v[0])
                            for j in range_constexpr(1, 16):
                                z = fx.math.absf(v[j])
                                amax = (amax > z).select(amax, z)
                            z = amax.shuffle_xor(1, 64)
                            amax = (amax > z).select(amax, z)
                            e = _e8m0(amax, 1.0 / 6.0) if a4 else _e8m0(amax)
                            scale = (e << 23).bitcast(fx.Float32)
                            if const_expr(a4):  # 8 e2m1 codes per dword
                                w = []
                                for q in range_constexpr(2):
                                    pk = fx.Int32(0)
                                    for b in range_constexpr(4):
                                        pk = _fp4x2(pk, v[8 * q + 2 * b], v[8 * q + 2 * b + 1], scale, b)
                                    w.append(pk)
                            else:
                                w = [_fp8(_fp8(fx.Int32(0), v[4 * q], v[4 * q + 1], scale, False), v[4 * q + 2],
                                          v[4 * q + 3], scale, True) for q in range_constexpr(4)]
                            code = Vec.from_elements(w, fx.Int32)
                            e1, e2, e3 = e.shuffle_xor(2, 64), e.shuffle_xor(4, 64), e.shuffle_xor(6, 64)
                            word = (e & 255) | ((e1 & 255) << 8) | ((e2 & 255) << 16) | ((e3 & 255) << 24)
                        else:
                            code = cur[p]
                            word = fx.Int32(buffer_ops.buffer_load(xsr, token * (H // 128) + c // 8, vec_width=1,
                                                                   dtype=fx.Int32, mask=okc & (tx % 8 == 0)))
                        held.append((c, okc, code, word))
                    row = me * TM + token
                    for kk in range_constexpr(TOPK):
                        dup = fx.Boolean(False)
                        for j in range_constexpr(kk):
                            dup = dup | (vld[j] & (dst[j] == dst[kk]))
                        go = vld[kk] & ~dup
                        if go:
                            dbase = _sel(pools, dst[kk])
                            rxr = buffer_ops.create_buffer_resource_from_addr(dbase + layout["rx"],
                                                                              num_records_bytes=world * TM * H)
                            rsr = buffer_ops.create_buffer_resource_from_addr(dbase + layout["rxs"],
                                                                              num_records_bytes=world * TM * (H // 32))
                            for c, okc, code, word in held:
                                buffer_ops.buffer_store(code, rxr, (row * (H * cb // 16) + c * cb) // 4, mask=okc,
                                                        cache_modifier=SYS)
                                buffer_ops.buffer_store(word, rsr, row * (H // 128) + c // 8, mask=okc & (tx % 8 == 0),
                                                        cache_modifier=SYS)
                        if late:
                            # route kk - 1's rows are acknowledged once at most route kk's stores are outstanding;
                            # the wave counts itself for it in LDS. Vector memory instructions complete in issue
                            # order, reads and writes mixed (CDNA4 ISA, VM_CNT; buffer ops only, flat ops may
                            # complete out of order), so the load_row(token + 1) prefetch issued before them is
                            # covered too. A write counts once it reaches L2; one sender's xGMI traffic arrives in
                            # issue order (measured on MI355X, not a documented guarantee)
                            if const_expr(kk > 0):
                                if go:
                                    fx.rocdl.s_waitcnt(vmcnt=2 * passes)
                                else:
                                    fx.rocdl.s_waitcnt(vmcnt=0)
                                if tx % 64 == 0:
                                    llvm.AtomicRMWOp(llvm.AtomicBinOp.add,
                                                     _lds_ptr(base, ACKED + (i * TOPK + kk - 1) * 4),
                                                     fx.Int32(1).ir_value(), llvm.AtomicOrdering.monotonic,
                                                     syncscope="workgroup", alignment=4)
                            if const_expr(kk == TOPK - 1):
                                fx.rocdl.s_waitcnt(vmcnt=0)
                                if tx % 64 == 0:
                                    llvm.AtomicRMWOp(llvm.AtomicBinOp.add,
                                                     _lds_ptr(base, ACKED + (i * TOPK + kk) * 4),
                                                     fx.Int32(1).ir_value(), llvm.AtomicOrdering.monotonic,
                                                     syncscope="workgroup", alignment=4)
                if i + 1 < max_tok:
                    cur = nxt
        else:
            if late:
                # the last wave claims a route's record slot once its rows (sent at the first route of the same
                # destination) are acknowledged by every sending wave: slot order follows arrival order
                vk = ok & (eid >= 0) & (eid < epr * world)
                dk = eid // epr
                kp = k
                for j in range_constexpr(TOPK - 2, -1, -1):
                    ej = fx.Int32(llvm.load(T.i32, _lds_ptr(ids_lds, (tt * TOPK + j) * 4), alignment=4))
                    kp = ((k > j) & (ej >= 0) & (ej < epr * world) & (ej // epr == dk)).select(fx.Int32(j), kp)
                slot_a = vk.select(tt * TOPK + kp, fx.Int32(0))
                pend = vk
                polls = fx.Int32(0)
                while fx.rocdl.ballot(T.i64, pend) != 0:
                    na = fx.Int32(llvm.load(T.i32, _lds_ptr(base, ACKED + slot_a * 4), alignment=4, volatile_=True))
                    rdy = pend & (na == pw // 64)
                    if rdy:
                        claim_one()
                    pend = pend & ~rdy
                    if fx.rocdl.ballot(T.i64, pend) != 0:
                        fx.rocdl.s_sleep(1)
                        if const_expr(SPIN_TRAP > 0):
                            # a miscount of the acks (passes, stores per pass) traps instead of hanging
                            polls = polls + 1
                            if polls >= SPIN_TRAP:
                                llvm.inline_asm(None, [], "s_trap 2", "", has_side_effects=True)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        if tx == 0:
            last = fx.Int32(0)
            old = _atomic_agent(llvm.AtomicBinOp.add, loc + (LOC_ARR_G + 16 * (bid % ARRIVE_GROUPS)) * 4, 1)
            if old == nd // ARRIVE_GROUPS - 1:
                old2 = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_ARR * 4, 1)
                last = (old2 == ARRIVE_GROUPS - 1).select(fx.Int32(1), fx.Int32(0))
            llvm.StoreOp(_raw(last), _lds_ptr(base, 520), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if fx.Int32(llvm.load(T.i32, _lds_ptr(base, 520), alignment=4)) == 1:
            if tx < world:
                _store32_sys(_sel(ctls, tx) + (CTL_ARRIVE + 64 * me), ep + 1)
            if tx < ARRIVE_GROUPS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_ARR_G + 16 * tx) * 4, 0)
            if tx == 0:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_ARR * 4, 0)

    return dispatch


@functools.cache
@launcher
def compile_fused(*, world, epr, nd, nw, bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, quant_in=True, nslot=TOPK,
                  shared_expert=False, retfp8=False, a4=False, shared_split=False, mix=False, a4g2=False,
                  tile_major=False, reg_epi=False, dec_rec=False, early_claims=False):
    """One persistent launch of ``nw`` workgroups: dispatch (the first ``nd`` of them), GEMM1, GEMM2, combine
    (``nslot``: inbox rows per token of the pool, 7 in a pool with the shared expert; ``shared_expert``: and the shared
    expert; ``retfp8``: the routed rows return as MXFP8; ``a4``: the routed rows go out as MXFP4; ``mix`` (64-row tier,
    MXFP4 rows): experts with more than 64 rows in 128-row blocks; ``a4g2`` (MXFP4 rows): the routed GEMM1 writes
    MXFP4 activations and the routed GEMM2 runs FP4 x FP4; ``shared_split`` (with the shared expert in smaller blocks
    than the launch's): its GEMM2 tiles over the 8 XCD queues by column tile; ``tile_major`` (blocks of 64 rows or
    more; the host's 128-row tier): an expert's tiles in its XCD run column tile by column tile; ``reg_epi`` (with
    ``retfp8``): the routed GEMM2 tiles quantize the MXFP8 return from their accumulators; ``dec_rec``: a work item's
    expert comes from one LDS record; ``early_claims`` (blocks below ``LATE_CLAIM_BM`` rows): every record slot is
    claimed at once; module docstring)."""
    assert nslot in (TOPK, TOPK + 1) and (nslot == TOPK + 1 or not shared_expert)
    assert not tile_major or bm >= 64
    assert not a4g2 or a4
    assert not reg_epi or retfp8
    assert not early_claims or bm < LATE_CLAIM_BM
    r8 = {"retfp8": True} if retfp8 else {}
    a4k = {"a4": True} if a4 else {}
    g1o = {"a4out": True} if a4g2 else {}
    g2a = {"a4": True} if a4g2 else {}
    nt = 64 * nwv
    assert not mix or (bm == 64 and a4)
    tl = {"tid_lim": MIX_TID} if mix else {}
    g1, tn1, lds1 = _gemm1_tile(world=world, epr=epr, kw=kw, pf=pf1, bm=bm, ni=ni, nbuf=nb1, nwv=nwv, hot=hot,
                                shared=shared_expert, **a4k, **tl, **g1o)
    c1 = I // tn1
    dret = retfp8 and bm >= DRET_BM  # the routed GEMM2 tiles retire one tile late (``DRET_BM``)
    rek = {"reg_epi": True} if reg_epi else {}
    g2, lds2 = _gemm2_tile(world=world, epr=epr, tn=tn2, bm=bm, pf=pf2, nbuf=nb2, signal=c1, hot=hot, nwv=nwv,
                           shared=shared_expert, nslot=nslot, **r8, **tl, **g2a, **rek,
                           **({"dret": True} if dret else {}))
    c2 = H // tn2
    # the shared expert's block rows: the launch's, at most SHARED_MAX_BM (a 128-row launch runs 64-row shared blocks)
    sbm = min(bm, SHARED_MAX_BM)
    # with smaller shared blocks than the launch's, every shared GEMM1 tile runs before the arrival wait: the FP8 GEMM1
    # body inside the work loop makes the 128-row routed GEMM1 body spill (scratch reloads in its K loop, +18-27 us)
    early_all = shared_expert and sbm < bm
    assert not shared_split or early_all
    if shared_expert:
        assert not quant_in and epr < NE_MAX and bm % sbm == 0
        snb1, snb2 = (nb1, nb2) if sbm == bm else (SHARED_NB1, SHARED_NB2)
        sh1 = dict(world=world, epr=epr, kw=kw, pf=SHARED_PF1, bm=sbm, ni=ni, nbuf=snb1, nwv=nwv, hot=hot, shared=True,
                   fp8=True)
        g1s, tn1s, lds1s = _gemm1_tile(**sh1)
        # its early tiles: non-temporal weight loads, cached where every shared block runs early (the blocks of a
        # column tile run on one XCD and share its weights in L2; 2-4 us faster than non-temporal at 576-768 tokens)
        g1e = g1s if early_all else _gemm1_tile(**sh1, early=True)[0]
        g2s, lds2s = _gemm2_tile(world=world, epr=epr, tn=tn2, bm=sbm, pf=SHARED_PF2, nbuf=snb2, signal=c1, hot=hot,
                                 nwv=nwv, shared=True, fp8=True, nslot=nslot)
        assert tn1s == tn1
    if mix:
        mc = MIX_CFG
        g1b, tn1b, lds1b = _gemm1_tile(world=world, epr=epr, kw=mc["kw"], pf=mc["pf1"], bm=128, ni=mc["ni"],
                                       nbuf=mc["nb1"], nwv=nwv, hot=hot, shared=shared_expert, **a4k, **g1o)
        g2b, lds2b = _gemm2_tile(world=world, epr=epr, tn=tn2, bm=128, pf=mc["pf2"], nbuf=mc["nb2"], signal=c1, hot=hot,
                                 nwv=nwv, shared=shared_expert, nslot=nslot, **r8, **g2a, **rek)
        assert tn1b == tn1 and nwv == 8
    lk = {"late_from": TM + 1} if early_claims else {}
    dispatch = _dispatch_phase(world=world, epr=epr, nd=nd, nt=nt, quant_in=quant_in, **r8, **a4k, **lk)
    red = _reduce_tile(world=world, epr=epr, nslot=nslot, shared=shared_expert)
    redw = _reduce_wide(world=world, epr=epr, nt=nt, nw=nw, nslot=nslot, shared=shared_expert, **r8)
    layout = pool_layout(world, epr, nslot)
    assert epr <= NE_MAX and nd <= nw and nd % ARRIVE_GROUPS == 0
    # an MXFP4 routed GEMM1 (``a4g2``: GEMM2) ring is smaller than the FP8 one
    lds = max(lds1, lds2, lds1s if shared_expert else 0, lds2s if shared_expert else 0)
    if mix:
        lds = max(lds, lds1b, lds2b)
    xs = bm >= 64  # one work queue per XCD (when an expert has several blocks)
    pf_on = nwv == 8  # weight prefetch during the arrival wait
    late_pop = bm >= 64  # late claim of the own queue's last items
    name = (f"moe_fused_ep{world}x{epr}_{'a4' if a4 else 'a8'}w4_h5120_i2304_bm{bm}_g1_tn{tn1}_kw{kw}_pf{pf1}_r{nb1}"
            f"_g2_tn{tn2}_pf{pf2}_r{nb2}_nd{nd}_nw{nw}_w{nwv}" + ("" if quant_in else "_fp8in")
            + (f"_shared{'' if sbm == bm else sbm}" if shared_expert else "_s7" if nslot > TOPK else "")
            + ("_r8" if retfp8 else "") + ("_ss" if shared_split else "") + ("_mix128" if mix else "")
            + ("_g2a4" if a4g2 else "") + ("_tm" if tile_major else "") + ("_re" if reg_epi else "")
            + ("_dr" if dec_rec else "") + ("_ec" if early_claims else ""))
    if dret:
        flush = _retire_pending_for(world, tn2)

    DREC_OFF = PLAN_BYTES + (16 if dret else 0)  # dec_rec's records (32 bytes each): past the plan and the dret word

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds + PLAN_BYTES + (16 if dret else 0) + (2048 if dec_rec else 0), 16]

    @flyc.kernel(name=name, known_block_size=[nt, 1, 1])
    def kernel(X: fx.Tensor, XS: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor, LOC: fx.Tensor,
               READY: fx.Tensor, me: fx.Int32, m: fx.Int32, rows: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, c0: fx.Int64, c1_: fx.Int64, c2_: fx.Int64, c3: fx.Int64, c4: fx.Int64, c5: fx.Int64,
               c6: fx.Int64, c7: fx.Int64):
        pools = [p0, p1, p2, p3, p4, p5, p6, p7][:world]
        ctls = [c0, c1_, c2_, c3, c4, c5, c6, c7][:world]
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        plan = base + lds
        tx = fx.thread_idx.x
        lane, wave = tx % 64, fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        bid = fx.Int32(fx.block_idx.x)
        loc = _tensor_addr(LOC)
        ready = _tensor_addr(READY)
        pool = _sel(pools, me)
        ctl = _sel(ctls, me)
        xcd = _xcc_id()
        qh = loc + (LOC_QH + 16 * xcd) * 4
        done = loc + LOC_DONE * 4
        ep = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(LOC[LOC_EP]))))
        par = ep & 1
        _trace(loc, bid, 0)
        if bid < nd:
            dispatch(plan, bid, me, m, ep, par, X, XS, TID, TW, pools, ctls, loc)
        _trace(loc, bid, 1)
        if const_expr(shared_expert):
            ns = (m + (sbm - 1)) // sbm  # the shared expert's blocks (sbm rows), the plan's first
            # with at most SHARED_EARLY of them (every one when early_all), workgroup nd + j (j < nw - nd, then
            # j + nw - nd, ...) runs a GEMM1 tile of column group g = j / (8 npre)
            # (8 column tiles, the last group cw <= 8): column tile 8 g + w % cw of block w / cw, w = j % (8 npre). A
            # full group's XCD runs every block of its column tiles, a partial group's blocks spread over the XCDs.
            npre = ns if early_all else (ns <= SHARED_EARLY).select(ns, fx.Int32(0))
            jp = bid - nd
            while (jp >= 0) & (jp < npre * c1):
                grp = jp // (XCDS * npre)
                wp = jp - grp * (XCDS * npre)
                cw = c1 - grp * XCDS
                cw = (cw < XCDS).select(cw, fx.Int32(XCDS))
                sbp = wp // cw
                nbp = grp * XCDS + wp % cw
                nrp = (m - sbp + ns - 1) // ns
                nrp = (nrp < fx.Int32(sbm)).select(nrp, fx.Int32(sbm))
                g1e(base, sbp, sbp * (sbm // 16), nbp, fx.Int32(epr), sbp, ns, m, ns > 1, _uniform((nrp + 15) // 16),
                    _tensor_addr(X), _tensor_addr(XS), pool + layout["meta"], W13, WS13, Q, S, rows, ready)
                fx.gpu.barrier()
                jp = jp + (nw - nd)
        def pop():
            """Thread 0: the next work item. Items [0, nw) come from the queue of this XCD (``8 k + xcd``), the later
            ones from one global queue: the first wave of pops does not contend on one word, and a workgroup that
            has started never waits for an item that no running workgroup can take."""
            it = xcd + XCDS * _atomic_agent(llvm.AtomicBinOp.add, qh, 1)
            if it >= nw:
                it = nw + _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_QG * 4, 1)
            return it

        first = fx.Int32(0)
        if tx == 0:
            if const_expr(xs):
                first = _atomic_agent(llvm.AtomicBinOp.add, qh, 1)
            else:
                first = pop()
        if const_expr(pf_on):
            if tx == 0:
                llvm.StoreOp(_raw(first), _lds_ptr(plan, 512), alignment=4)
                llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(plan, ARRV), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
        if wave == 0:
            got = (lane < world).select(_load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1)
            while fx.rocdl.ballot(T.i64, (got - (ep + 1)) < 0) != 0:  # wrap-safe: the epoch counts every call
                fx.rocdl.s_sleep(1)
                got = (lane < world).select(_load_sys(ctl + CTL_ARRIVE + lane * 64), ep + 1)
            if const_expr(pf_on):
                if tx == 0:
                    llvm.StoreOp(_raw(fx.Int32(1)), _lds_ptr(plan, ARRV), alignment=4)
            if const_expr(retfp8):  # every rank stored its flag before its arrival: whether all return MXFP8
                f8 = (lane >= world) | (_load_sys(ctl + CTL_RF8 + lane * 64) == _rf_tag(ep))
                all8 = (fx.rocdl.ballot(T.i64, f8) == fx.Int64(-1)).select(fx.Int32(1), fx.Int32(0))
                if lane == 0:
                    llvm.StoreOp(_raw(all8), _lds_ptr(plan, RET_LDS), alignment=4)
            if const_expr(a4):  # a rank that sent other rows (a different rows hint): trap, do not read them
                if bid == 0:
                    f4 = (lane >= world) | (_load_sys(ctl + CTL_RF4 + lane * 64) == _rf_tag(ep))
                    if fx.rocdl.ballot(T.i64, f4) != fx.Int64(-1):
                        llvm.inline_asm(None, [], "s_trap 2", "", has_side_effects=True)
        else:
            if const_expr(pf_on):
                # While the ranks' rows arrive, HBM is idle: the other waves read the weights of the workgroup's
                # first GEMM1 tile into the caches in K order (one dword per 64-byte line), PF_WIN loads in flight,
                # until wave 0 sees the arrival. The tile is the guess "block b is expert b".
                pfi = _plan_u(plan, 512)
                if const_expr(xs):
                    pfi = xcd + XCDS * pfi  # the first pop is the XCD queue index here
                pe = pfi // c1
                pc = pfi - pe * c1
                pe_ok = pe < epr
                if const_expr(shared_expert):
                    pe = pe - (m + (sbm - 1)) // sbm  # the shared blocks first
                    pe_ok = (pe >= 0) & (pe < epr)
                wpf = buffer_ops.create_buffer_resource(
                    W13, max_size=False, num_records_bytes=2 * I * H // 2,
                    base_byte_offset=fx.Int64(pe_ok.select(pe, fx.Int32(0))) * (2 * I * H // 2))
                lines = tn1 * H // (KT1 * 64)  # 64-byte lines of the tile per K step
                npass = -(-lines // (64 * (nwv - 1)))
                pline = [(wave - 1) * 64 + lane + j * 64 * (nwv - 1) for j in range_constexpr(npass)]
                poff = [(pc * (tn1 * H) + (pline[j] // 16) * (KT1 * 1024) + (pline[j] % 16) * 64) // 4
                        for j in range_constexpr(npass)]
                pacc = fx.Int32(0)
                pk = fx.Int32(0)
                arrv = pe_ok.select(fx.Int32(0), fx.Int32(1))
                while (pk < PF_STEPS) & (arrv == 0):
                    vs = [fx.Int32(buffer_ops.buffer_load(wpf, poff[j] + (pk + s) * 256, vec_width=1, dtype=fx.Int32,
                                                          mask=(pline[j] < lines) & (pk + s < KT1),
                                                          cache_modifier=0))
                          for s in range_constexpr(PF_WIN) for j in range_constexpr(npass)]
                    for v in vs:
                        pacc = pacc ^ v
                    pk = pk + PF_WIN
                    arrv = fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(
                        T.i32, _lds_ptr(plan, ARRV), alignment=4, volatile_=True)))))
                llvm.StoreOp(_raw(pacc), _lds_ptr(base, tx * 4), alignment=4)
        fx.gpu.barrier()
        _trace(loc, bid, 2)
        if wave == 0:
            if const_expr(shared_expert):
                # plan expert 0 is the shared expert (the rank's own rows), plan expert e + 1 is local expert e
                lx = (lane + 63) & 63
                c = (lx < epr).select(_load_sys(ctl + CTL_CNT + (par * 64 + lx) * CNT_STRIDE), fx.Int32(0))
                c = (lane == 0).select(m, c)
            else:
                c = (lane < epr).select(_load_sys(ctl + CTL_CNT + (par * 64 + lane) * CNT_STRIDE), fx.Int32(0))
            blocks = (c + (bm - 1)) // bm
            if const_expr(shared_expert and sbm != bm):
                blocks = (lane == 0).select((c + (sbm - 1)) // sbm, blocks)  # the shared expert's blocks have sbm rows
            if const_expr(mix):
                # a routed expert with more than bm rows: 128-row blocks; the first 16-row unit of every expert
                big = c > bm
                if const_expr(shared_expert):
                    big = big & (lane != 0)
                blocks = big.select((c + 127) // 128, blocks)
                units = blocks * big.select(fx.Int32(8), fx.Int32(bm // 16))
                llvm.StoreOp(_raw(_wave_incl_scan(units) - units), _lds_ptr(plan, UNITS + lane * 4), alignment=4)
            end = _wave_incl_scan(blocks)
            if const_expr(xs):
                llvm.StoreOp(_raw(_wave_incl_scan((c > 0).select(fx.Int32(1), fx.Int32(0)))),
                             _lds_ptr(plan, NEXP + lane * 4), alignment=4)
            llvm.StoreOp(_raw(c), _lds_ptr(plan, lane * 4), alignment=4)
            llvm.StoreOp(_raw(end), _lds_ptr(plan, 256 + lane * 4), alignment=4)
            if const_expr(dec_rec):
                # per plan expert one 32-byte record: rows, first block, end block, first unit, and the rows over the
                # blocks as quotient and remainder (block j of nbe takes rows j, j + nbe, ..: q + (j < r) of them)
                urec = (_wave_incl_scan(units) - units) if mix else fx.Int32(0)
                nbe = (blocks > 0).select(blocks, fx.Int32(1))
                rq = _udiv(c, nbe)
                llvm.StoreOp(_raw(Vec.from_elements([c, end - blocks, end, urec], fx.Int32)),
                             _lds_ptr(plan, DREC_OFF + lane * 32), alignment=16)
                llvm.StoreOp(_raw(Vec.from_elements([rq, c - rq * nbe, fx.Int32(0), fx.Int32(0)], fx.Int32)),
                             _lds_ptr(plan, DREC_OFF + lane * 32 + 16), alignment=16)
        if tx == 0:
            llvm.StoreOp(_raw(first), _lds_ptr(plan, 512), alignment=4)
            if const_expr(dret):  # no pending routed GEMM2 tile
                llvm.StoreOp(_raw(fx.Int32(0)), _lds_ptr(plan, PLAN_BYTES), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()

        def plan_word(i):
            return fx.Int32(fx.rocdl.readfirstlane(T.i32, _raw(fx.Int32(llvm.load(T.i32, _lds_ptr(plan, i * 4),
                                                                                    alignment=4)))))

        nblk = plan_word(64 + 63)
        n1 = nblk * c1
        total = n1 + nblk * c2
        meta = pool + layout["meta"]
        rx = pool + layout["rx"]
        rxs = pool + layout["rxs"]
        _trace(loc, bid, 3)

        if (nblk == 0) & (bid == 0):
            if tx < world:
                    _atomic_sys_add(_sel(ctls, tx) + (CTL_FIN + 64 * me), 1)

        shx = shared_split  # shared GEMM2 tiles by column (docstring): -6..-9 us at T 612-720, +3..+19 hot

        def q_sh(y):
            """The shared GEMM2 tiles in XCD ``y``'s queue (``shx``): column tiles y, y + 8, .. of each shared block."""
            return ((c2 - y + XCDS - 1) // XCDS) * npre if const_expr(shx) else fx.Int32(0)

        def q_size(y):
            """Items of XCD ``y``'s queue: the GEMM1 tiles, then (``shx``) its shared GEMM2 tiles, then the routed GEMM2
            tiles, of its run of consecutive blocks (an expert's blocks stay on one or two XCDs, whose L2 then serves
            its weights to all of them)."""
            return (q_lo(y + 1) - q_lo(y)) * (c1 + c2) + q_sh(y)

        def q_lo(y):
            if const_expr(shx):  # routed blocks only: the shared ones are in every queue by column (q_sh)
                return npre + (y * (nblk - npre)) // XCDS
            if const_expr(shared_expert):
                # the shared blocks whose GEMM1 ran early (queue-first, in run 0) do not count in the split
                return (y * (nblk - npre)) // XCDS + (fx.Int32(y) > 0).select(npre, fx.Int32(0))
            return (y * nblk) // XCDS

        def q_addr(y):
            return loc + (LOC_QH + 16 * y) * 4

        def next_item(q, popped, cur=None, recheck=False):
            """Thread 0: item ``q`` of the own XCD's queue (``q << 3 | xcd``), else one of the other queue with the most
            items left, else -1. ``recheck``: claim ``q`` again when the current item ``cur``
            was one of the own queue's last."""
            res = fx.Int32(-1)
            if tx == 0:
                if xm:
                    if const_expr(recheck):
                        # the current item was one of the own queue's last: its early claim went to a scratch word
                        if (cur >= 0) & (cur >= _plan_u(plan, TAIL_LIM)):
                            q = _atomic_agent(llvm.AtomicBinOp.add, qh, 1)
                    res = (q < q_size(xcd)).select((q << 3) | xcd, fx.Int32(-1))
                    if res < 0:
                        best = fx.Int32(0)
                        for d in range_constexpr(1, XCDS):
                            y = (xcd + d) & (XCDS - 1)
                            rem = q_size(y) - _load_sys(q_addr(y))
                            c = (rem > 0).select((rem << 3) | y, fx.Int32(0))
                            best = (c > best).select(c, best)
                        if best > 0:
                            # one steal attempt, deliberately: when it loses the race (qs >= the queue's size) the
                            # workgroup retires even if another queue still has items; their owners drain them, at
                            # the cost of some tail imbalance (a retry over the next candidates is not measured)
                            ys = best & (XCDS - 1)
                            qs = _atomic_agent(llvm.AtomicBinOp.add, q_addr(ys), 1)
                            res = (qs < q_size(ys)).select((qs << 3) | ys, fx.Int32(-1))
                else:
                    # one queue: items [0, nw) by XCD (8 q + xcd), the later ones from the global head
                    res = q
                    if const_expr(not popped):
                        res = xcd + XCDS * q
                        if res >= nw:
                            res = nw + _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_QG * 4, 1)
                    res = (res < total).select(res, fx.Int32(-1))
            return res

        if const_expr(xs):
            # an expert with several blocks: one queue per XCD, so that the XCD's L2 serves its weights to its blocks
            xm = nblk > plan_word(NEXP // 4 + 63)
            it0 = next_item(first, False)
            if tx == 0:
                llvm.StoreOp(_raw(it0), _lds_ptr(plan, 512), alignment=4)
                if const_expr(late_pop):
                    lim = xm.select(xcd + XCDS * (q_size(xcd) - SYNC_TAIL), fx.Int32(0x7FFFFFFF))
                    llvm.StoreOp(_raw(lim), _lds_ptr(plan, TAIL_LIM), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
        def pop_x():
            """Thread 0: the next index of this XCD's queue (one queue: the next item)."""
            r = fx.Int32(0)
            if tx == 0:
                if xm:
                    r = _atomic_agent(llvm.AtomicBinOp.add, qh, 1)
                else:
                    r = pop()
            return r

        item = plan_word(128)
        tg1 = fx.Int64(0)
        tg2 = fx.Int64(0)
        limit = fx.Int32(0x7FFFFFFF) if xs else total
        while (item >= 0) & (item < limit):
            nxt = fx.Int32(0)
            if const_expr(xs):
                qy = item & (XCDS - 1)
                qi = item >> 3
                n1y = (q_lo(qy + 1) - q_lo(qy)) * c1
                nshy = q_sh(qy)
                is1 = (xm & (qi < n1y)) | (~xm & (item < n1))
                jj = xm.select(q_lo(qy) * c1 + qi, item)
                jj = is1.select(jj, xm.select(q_lo(qy) * c2 + qi - n1y - nshy, item - n1))
                per = is1.select(fx.Int32(c1), fx.Int32(c2))
                mb = is1.select(jj // c1, jj // c2) if dec_rec else jj // per
                nbt = jj - mb * per
                if const_expr(shx):  # the shared GEMM2 tiles: column tile qy + 8 c of shared block b
                    so = qi - n1y
                    shi = xm & (so >= 0) & (so < nshy)
                    so = (so > 0).select(so, fx.Int32(0))
                    npg = (npre > 0).select(npre, fx.Int32(1))
                    sc = _udiv_small(so, npg) if dec_rec else so // npg
                    mb = shi.select(so - sc * npg, mb)
                    nbt = shi.select(qy + XCDS * sc, nbt)
                if const_expr(not late_pop):
                    nxt = pop_x()
                else:
                    # no branch around the claim: the early claim of one of the own queue's last items goes to a
                    # scratch word, next_item claims again
                    if tx == 0:
                        if xm:
                            late = item >= _plan_u(plan, TAIL_LIM)
                            nxt = _atomic_agent(llvm.AtomicBinOp.add, late.select(loc + LOC_QX * 4, qh), 1)
                        else:
                            nxt = pop()
            else:
                if tx == 0:
                    nxt = pop()
                is1 = item < n1
                jj = is1.select(item, item - n1)
                per = is1.select(fx.Int32(c1), fx.Int32(c2))
                mb = jj // per
                nbt = jj - mb * per
            # the item's expert: the count of experts whose blocks end at or before block mb (one LDS read per lane)
            end_l = fx.Int32(llvm.load(T.i32, _lds_ptr(plan, 256 + lane * 4), alignment=4))
            e = fx.Int32(fx.Int64(llvm.intr_ctpop(_raw(fx.Int64(fx.rocdl.ballot(T.i64, end_l <= mb))))))
            if const_expr(dec_rec):  # the expert's record in two LDS reads issued together
                rec = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(plan, DREC_OFF + e * 32), alignment=16))
                rec2 = Vec(llvm.load(T.vec(2, T.i32), _lds_ptr(plan, DREC_OFF + e * 32 + 16), alignment=8))
                cnt, fb, eb = (_uniform(fx.Int32(rec[i])) for i in range(3))
                urec = _uniform(fx.Int32(rec[3]))
                rq, rr = _uniform(fx.Int32(rec2[0])), _uniform(fx.Int32(rec2[1]))
                j0 = mb - fb
                js = eb - fb
                multi = js > 1
            else:
                fb = (e == 0).select(fx.Int32(0), plan_word(64 + (e > 0).select(e - 1, fx.Int32(0))))
                # block b of an expert with nbe blocks takes records b, b + nbe, ...: records arrive clustered by
                # source rank, so a contiguous split sends a hot expert's GEMM2 returns over one or two links at a time
                j0 = mb - fb
                js = plan_word(64 + e) - fb
                cnt = plan_word(e)
                multi = (plan_word(64 + e) - fb) > 1
            if const_expr(xs and tile_major):
                # the item's place in the run [lo, hi) of the expert's blocks on this XCD: column tile i2 // nbx of
                # block lo + i2 % nbx (the queue's order of a run is otherwise block by block)
                rm = xm & multi
                if const_expr(shared_expert):
                    rm = rm & (e != 0)
                if const_expr(shx):
                    rm = rm & ~shi
                xlo, xhi = q_lo(qy), q_lo(qy + 1)
                lo = (fb > xlo).select(fb, xlo)
                hi = (fb + js < xhi).select(fb + js, xhi)
                nbx = (hi - lo > 0).select(hi - lo, fx.Int32(1))
                i2 = jj - lo * per
                if const_expr(dec_rec):  # (i2 >= 0 where rm holds, below nbx * per)
                    i2 = (i2 > 0).select(i2, fx.Int32(0))
                    q2 = _udiv_small(i2, nbx)
                    mb = rm.select(lo + i2 - q2 * nbx, mb)
                    nbt = rm.select(q2, nbt)
                else:
                    mb = rm.select(lo + i2 % nbx, mb)
                    nbt = rm.select(i2 // nbx, nbt)
                j0 = mb - fb
            ub = mb * (bm // 16)
            if const_expr(shared_expert and sbm != bm):
                # the shared blocks (sbm rows each) come first in the operand scratch, the routed blocks after them
                ub = (e == 0).select(mb * (sbm // 16), ub - plan_word(64) * ((bm - sbm) // 16))
            bmx = fx.Int32(bm)
            if const_expr(mix):
                big = cnt > bm  # (the shared expert's count is the rank's tokens: the plan's lane 0 decides below)
                if const_expr(shared_expert):
                    big = big & (e != 0)
                bmx = big.select(fx.Int32(128), bmx)
                ub = (urec if dec_rec else plan_word(UNITS // 4 + e)) + j0 * (bmx // 16)
            # rows j0, j0 + js, ... below cnt: a prefix of the block's rows
            nrow = (rq + (j0 < rr).select(fx.Int32(1), fx.Int32(0))) if dec_rec else (cnt - j0 + js - 1) // js
            nrow = (nrow < bmx).select(nrow, bmx)
            live = _uniform((nrow + 15) // 16)
            if const_expr(TRACE):
                t_a = _rt()
            if const_expr(dret):  # any item but a routed GEMM2 tile retires the pending one first
                other = is1
                if const_expr(shared_expert):
                    other = other | (e == 0)
                if other:
                    flush(plan + PLAN_BYTES, ready, done, nblk, ctls, me)
            if const_expr(shared_expert):
                sh = e == 0
                e = sh.select(fx.Int32(epr), e - 1)
                if is1:
                    if sh:
                        if const_expr(not early_all):  # (else every shared GEMM1 tile ran early)
                            if mb >= npre:  # the early blocks' GEMM1 ran before the arrival wait
                                g1s(base, mb, ub, nbt, e, j0, js, cnt, multi, live, _tensor_addr(X), _tensor_addr(XS),
                                    meta, W13, WS13, Q, S, rows, ready)
                    else:
                        if const_expr(mix):
                            if big:
                                g1b(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S,
                                    rows, ready)
                            else:
                                g1(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S,
                                   rows, ready)
                        else:
                            g1(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S, rows,
                               ready)
                else:
                    if sh:
                        g2s(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows, ready,
                            done, nblk, ctls, me, plan)
                    else:
                        if const_expr(mix):
                            if big:
                                g2b(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows,
                                    ready, done, nblk, ctls, me, plan)
                            else:
                                g2(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows,
                                   ready, done, nblk, ctls, me, plan)
                        else:
                            g2(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows, ready,
                               done, nblk, ctls, me, plan)
            else:
                if is1:
                    if const_expr(mix):
                        if big:
                            g1b(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S, rows,
                                ready)
                        else:
                            g1(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S, rows,
                               ready)
                    else:
                        g1(base, mb, ub, nbt, e, j0, js, cnt, multi, live, rx, rxs, meta, W13, WS13, Q, S, rows, ready)
                else:
                    if const_expr(mix):
                        if big:
                            g2b(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows,
                                ready, done, nblk, ctls, me, plan)
                        else:
                            g2(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows,
                               ready, done, nblk, ctls, me, plan)
                    else:
                        g2(base, mb, ub, nbt, e, j0, js, cnt, multi, live, meta, Q, S, W2, WS2, pools, rows, ready,
                           done, nblk, ctls, me, plan)
            fx.gpu.barrier()
            if const_expr(TRACE):
                t_b = _rt()
                if is1:
                    tg1 = tg1 + (t_b - t_a)
                else:
                    tg2 = tg2 + (t_b - t_a)
            if const_expr(xs):
                nxt = next_item(nxt, True, cur=item, recheck=late_pop)
            if tx == 0:
                llvm.StoreOp(_raw(nxt), _lds_ptr(plan, 512), alignment=4)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            item = plan_word(128)

        if const_expr(dret):
            flush(plan + PLAN_BYTES, ready, done, nblk, ctls, me)
        _trace(loc, bid, 4)
        if const_expr(TRACE):
            if tx == 0:
                fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + 16) * 4, fx.Int64, 8), tg1)
                fx.generic_store(_gptr(loc + (4096 + bid * TRACE_WORDS + 18) * 4, fx.Int64, 8), tg2)
        if tx < world:
            got = _load_sys(ctl + CTL_FIN + tx * 64)
            while (got - (ep + 1)) < 0:
                fx.rocdl.s_sleep(1)
                got = _load_sys(ctl + CTL_FIN + tx * 64)
        fx.gpu.barrier()
        _trace(loc, bid, 5)
        if const_expr(nwv == 8):
            redw(bid, TID, pool + layout["slots"], OUT, m, plan)
        else:
            for t in range(bid, m * REDUCE_SPLIT, fx.Int32(nw)):
                red(t // REDUCE_SPLIT, t % REDUCE_SPLIT, TID, pool + layout["slots"], OUT, m)
        _trace(loc, bid, 6)

        fx.gpu.barrier()
        if tx == 0:
            last = fx.Int32(0)
            old = _atomic_agent(llvm.AtomicBinOp.add, loc + (LOC_RETIRE_G + 16 * (bid % RETIRE_GROUPS)) * 4, 1)
            if old == nw // RETIRE_GROUPS - 1:
                old2 = _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_RETIRE * 4, 1)
                last = (old2 == RETIRE_GROUPS - 1).select(fx.Int32(1), fx.Int32(0))
            llvm.StoreOp(_raw(last), _lds_ptr(plan, 516), alignment=4)
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if plan_word(129) == 1:
            if tx < epr:
                _store32_sys(ctl + CTL_CNT + (par * 64 + tx) * CNT_STRIDE, 0)
            if tx < RETIRE_GROUPS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_RETIRE_G + 16 * tx) * 4, 0)
            if tx < XCDS:
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + (LOC_QH + 16 * tx) * 4, 0)
            if tx == 0:
                _atomic_agent(llvm.AtomicBinOp.xchg, done, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_RETIRE * 4, 0)
                _atomic_agent(llvm.AtomicBinOp.xchg, loc + LOC_QG * 4, 0)
                _atomic_agent(llvm.AtomicBinOp.add, loc + LOC_EP * 4, 1)

    @flyc.jit
    def launch(X: fx.Tensor, XS: fx.Tensor, TID: fx.Tensor, TW: fx.Tensor, W13: fx.Tensor, WS13: fx.Tensor,
               Q: fx.Tensor, S: fx.Tensor, W2: fx.Tensor, WS2: fx.Tensor, OUT: fx.Tensor, LOC: fx.Tensor,
               READY: fx.Tensor, me: fx.Int32, m: fx.Int32, rows: fx.Int32,
               p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64,
               p7: fx.Int64, c0: fx.Int64, c1_: fx.Int64, c2_: fx.Int64, c3: fx.Int64, c4: fx.Int64, c5: fx.Int64,
               c6: fx.Int64, c7: fx.Int64, stream: fx.Stream):
        kernel(X, XS, TID, TW, W13, WS13, Q, S, W2, WS2, OUT, LOC, READY, me, m, rows, p0, p1, p2, p3, p4, p5, p6, p7,
               c0, c1_, c2_, c3, c4, c5, c6, c7).launch(grid=(nw, 1, 1), block=(nt, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
