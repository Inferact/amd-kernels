# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Pure-Python geometry of the fused EP MoE for a per-rank token capacity ``tm``: pool layout, worst-case block
counts, scratch size and the limits a capacity must satisfy. No FlyDSL / torch import, so the arithmetic is unit
tested without a GPU (``tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/test_layout.py``)."""

H, I, E, TOPK = 5120, 2304, 48, 6  # E: the default local expert count (EPLB: any count up to NE_MAX per rank)
NE_MAX = 63  # the plan's wave scan and the counters hold up to 63 experts
TM = 1024  # default tokens per rank the arenas hold
ARRIVE_GROUPS = 16  # the dispatch workgroup count must be a multiple of it
DISPATCH_IDS = 64  # route ids of one chunk are read by the 64 lanes of one wave
DISPATCH_CHUNK = 8  # tokens of one dispatch chunk when a workgroup owns more than ``DISPATCH_IDS / TOPK`` (8 * 6 = 48)
ROW_BITS = 24  # a route record holds ``row | slot << 24``: the arena row ``me * tm + token`` has 24 bits
INT32 = 2**31  # offsets and ``num_records_bytes`` of the buffer resources are 32-bit
ND_CHOICES = (128, 256)  # dispatch workgroups per rank, smallest first


def pool_layout(world: int, epr: int = E, tm: int = TM) -> dict:
    """Byte offsets of a rank's pool: receive rows, their scales, route records, combine inbox."""
    rx = 0
    rxs = rx + world * tm * H
    meta = rxs + (world * tm * (H // 32) + 4095) // 4096 * 4096
    slots = meta + (epr * world * tm * 8 + 4095) // 4096 * 4096
    total = slots + tm * TOPK * H * 2
    return {"rx": rx, "rxs": rxs, "meta": meta, "slots": slots, "total": total}


def max_blocks(world: int, block_m: int, epr: int = E, tm: int = TM) -> int:
    """Bound on the row blocks one rank can receive: every one of its experts pads by < ``block_m`` rows."""
    return world * tm * TOPK // block_m + epr


def scratch_rows(world: int, epr: int = E, tm: int = TM, block_m: int = 128) -> int:
    """Rows of the GEMM1 -> GEMM2 scratch (``q`` has ``rows * I`` bytes, ``s`` ``rows * I / 32``): the worst case."""
    return max_blocks(world, block_m, epr, tm) * block_m


def max_tok(tm: int, nd: int) -> int:
    """Tokens one dispatch workgroup owns at most (the compile-time unroll of the dispatch phase)."""
    return (tm + nd - 1) // nd


def dispatch_nd(tm: int) -> int:
    """Dispatch workgroups per rank: 128 while one workgroup's tokens fit one unrolled pass (``max_tok * TOPK <= 64``,
    tm <= 1280: the default capacity is unchanged), else 256 (all persistent workgroups; above tm 2560 each runs a
    runtime loop of chunks of ``DISPATCH_CHUNK`` tokens)."""
    for nd in ND_CHOICES:
        if max_tok(tm, nd) * TOPK <= DISPATCH_IDS:
            return nd
    return ND_CHOICES[-1]


def dispatch_chunks(tm: int, nd: int | None = None) -> int:
    """Chunks (of ``DISPATCH_CHUNK`` tokens) the busiest dispatch workgroup runs at capacity ``tm``: 1 when the tokens
    are unrolled in one pass."""
    nd = dispatch_nd(tm) if nd is None else nd
    return 1 if max_tok(tm, nd) * TOPK <= DISPATCH_IDS else -(-max_tok(tm, nd) // DISPATCH_CHUNK)


def validate(world: int, epr: int, tm: int, nd: int | None = None, nw: int | None = None) -> None:
    """Assert the limits of capacity ``tm`` (raises ``AssertionError`` with the violated bound)."""
    assert world in (2, 4, 8), f"world {world}"
    assert 1 <= epr <= NE_MAX, f"epr {epr} outside 1..{NE_MAX}"
    assert tm >= 1 and tm % 16 == 0, f"tm {tm} must be a positive multiple of 16"
    nd = dispatch_nd(tm) if nd is None else nd
    assert nd % ARRIVE_GROUPS == 0, f"nd {nd} must be a multiple of {ARRIVE_GROUPS}"
    assert nw is None or nd <= nw, f"nd {nd} > nw {nw}"
    assert DISPATCH_CHUNK * TOPK <= DISPATCH_IDS  # a chunk's ids fit the last wave
    assert world * tm <= 1 << ROW_BITS, f"arena row {world * tm} needs more than {ROW_BITS} bits of a route record"
    arena = world * tm
    assert arena * H < INT32, f"arena bytes {arena * H} >= 2^31"
    assert epr * arena * 8 < INT32, f"route record bytes {epr * arena * 8} >= 2^31"
    assert tm * TOPK * H * 2 < INT32, f"combine inbox bytes {tm * TOPK * H * 2} >= 2^31"
    rows = scratch_rows(world, epr, tm)
    assert rows * I < INT32, f"scratch bytes {rows * I} (rows {rows}) >= 2^31"


def dispatch_chunks_of(bid: int, m: int, nd: int, chunk: int = DISPATCH_CHUNK) -> list:
    """The (first token, token count) chunks workgroup ``bid`` dispatches for ``m`` tokens: the arithmetic of
    ``_dispatch_phase`` (``tc = ceil(m / nd)`` contiguous tokens per workgroup, runtime loop of ``chunk`` tokens)."""
    tc = (m + nd - 1) // nd
    tok0 = bid * tc
    ntok = max(min(m - tok0, tc), 0)
    return [(tok0 + c0, min(chunk, ntok - c0)) for c0 in range(0, ntok, chunk)]


def chunk_plan(m: int, rows_max: int, cap: int) -> list:
    """Calls of one rank for ``m`` rows when the largest row count over the data-parallel ranks is ``rows_max``:
    ``[(lo, hi, rows_hint)]``, ``ceil(rows_max / cap)`` entries on EVERY rank (the kernel is a collective: all ranks
    make the same number of calls, an idle chunk is ``lo == hi``) of at most ``ceil(rows_max / n)`` rows each, so a
    step above the capacity splits evenly, not as ``cap`` + a few rows. ``rows_hint`` is the same on every rank
    (it picks the tile tier; the decision must come from ``rows_max``, never from the rank's own ``m``)."""
    assert 0 <= m <= rows_max and cap >= 1
    if rows_max == 0:
        return []
    n = -(-rows_max // cap)
    per = -(-rows_max // n)
    return [(min(c * per, m), min((c + 1) * per, m), min(per, rows_max - c * per)) for c in range(n)]
