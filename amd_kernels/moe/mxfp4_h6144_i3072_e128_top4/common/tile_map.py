# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

"""gemm1's expert-major tile order. Sorted rows come in expert order, so an expert's
valid m-blocks are one run ``[lo, hi)`` of ``sorted_expert_ids``; its (m, n) tiles
are listed together, n-major, so consecutive blocks share the W13 slab::

    tile_map[NB_N*lo + n*(hi - lo) + (m - lo)] = m << N_BITS | n  (n < NB_N)
    tile_map[valid_blocks*NB_N .. grid)        = -1               (idle blocks)
    tile_map[grid]                              = valid_blocks*NB_N

``tile_map_grid`` keeps the table's last ``CLAIM_COUNTERS`` entries past every valid
one, so they always come out -1: the persistent ``gemm1_prefill_h6144_i3072_persistent`` uses them as
its per-XCD claim counters (the non-persistent kernels see them as idle blocks).

Thread ``tid`` of CTA ``bx`` handles block ``bx*256 + tid``; ``lo`` / ``hi`` come from
two binary searches over the non-decreasing expert ids.

``a_group_bj > 0`` (h6144_i3072 prefill candidate, schedule-only: the same (m, n) tile set,
a within-run permutation): each run's tiles are grouped into 8-m-block x
``a_group_bj``-slab blocks, m fastest inside a block. W13-panel sharers (the cnt
m-blocks of one slab) stay adjacent 8-at-a-time (co-resident on one XCD, as in the
n-major order when cnt <= 8) while an A m-block's NB_N sharers collapse from stride
cnt (a full run apart at cnt=128) to stride 8 within a few 32-entry resident windows
— the cnt-strided A re-read hazard grows with tokens (pa5: gemm1_pp reads 7.78 ->
13.0 GB for 2x tokens).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from .loaders import _min

_THREADS = 256
_MAX_BLOCKS = (
    4096  # >= max_sorted / BM: 1409 at 32768 tokens (BM 128) and at 65536 (BM 256)
)
_SEARCH_STEPS = 13  # 2^13 > _MAX_BLOCKS
CLAIM_COUNTERS = 8  # one per XCD (gemm1_prefill_h6144_i3072_persistent)


def compile_tile_map(*, I: int, BM: int = 128, a_group_bj: int = 0):  # noqa: E741
    NB_N = I // 128
    N_BITS = (NB_N - 1).bit_length()
    N_CTAS = _MAX_BLOCKS // _THREADS
    TAIL_ITERS = (_MAX_BLOCKS * NB_N + 8 + CLAIM_COUNTERS) // (_THREADS * N_CTAS) + 1
    assert a_group_bj == 0 or NB_N % a_group_bj == 0

    if a_group_bj:
        _kdec = flyc.kernel(name=f"tile_map_agrp{a_group_bj}_i{I}_bm{BM}")
    else:
        _kdec = flyc.kernel

    def _pos(lo, m0, cnt, n, a_group_bj):
        """Entry index of tile (m0, n) of the run [lo, lo+cnt): base = n-major;
        a_group_bj > 0 = 8-m-block x a_group_bj-slab blocks, m fastest (the
        last m-group may be partial). a_group_bj is a trace-time int; n too."""
        if a_group_bj:
            mg = m0 // 8
            mi = m0 - mg * 8
            gs = _min(cnt - mg * 8, fx.Int32(8))
            return (
                lo * NB_N
                + mg * (8 * NB_N)
                + (n // a_group_bj) * (gs * a_group_bj)
                + (n % a_group_bj) * gs
                + mi
            )
        return lo * NB_N + cnt * n + m0

    @_kdec
    def kernel_tile_map(
        sorted_expert_ids: fx.Tensor,
        num_valid_ids: fx.Tensor,
        tile_map: fx.Tensor,
        grid_entries: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bx = fx.block_idx.x
        gtid = bx * _THREADS + tid
        vb = fx.Int32(num_valid_ids[0]) // BM  # valid blocks (num_valid is BM-padded)

        def _eid(i):
            return fx.Int32(sorted_expert_ids[i])

        def _bound(e, upper):
            """First index in [0, vb) whose expert id is > e (upper) / >= e (lower)"""
            lo = fx.Int32(0)
            n = vb
            for _ in range_constexpr(_SEARCH_STEPS):
                half = n // 2
                mid = lo + half
                probe = _eid(_min(mid, vb - 1))
                go_right = (n > 0) & ((probe <= e) if upper else (probe < e))
                lo = go_right.select(mid + 1, lo)
                n = go_right.select(n - half - 1, half)
            return lo

        m = gtid
        if m < vb:
            e = _eid(m)
            lo = _bound(e, False)
            hi = _bound(e, True)
            cnt = hi - lo
            for n in range_constexpr(NB_N):
                tile_map[_pos(lo, m - lo, cnt, n, a_group_bj)] = (m << N_BITS) | n
        tail0 = vb * NB_N
        for it in range_constexpr(TAIL_ITERS):
            i = tail0 + gtid + it * (_THREADS * N_CTAS)
            if i < grid_entries:
                tile_map[i] = fx.Int32(-1)
        if gtid == 0:
            tile_map[grid_entries] = tail0

    @flyc.jit
    def launch_tile_map_mxfp4_prefill(
        sorted_expert_ids: fx.Tensor,
        num_valid_ids: fx.Tensor,
        tile_map: fx.Tensor,
        grid_entries: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_tile_map(
            sorted_expert_ids, num_valid_ids, tile_map, grid_entries
        ).launch(grid=(N_CTAS, 1, 1), block=(_THREADS, 1, 1), stream=stream)

    return launch_tile_map_mxfp4_prefill


def tile_map_grid(num_m_blocks: int, I: int) -> int:  # noqa: E741
    """gemm1 grid for the table: every (m, n) tile of the allocation, rounded to 8
    XCDs, plus the CLAIM_COUNTERS spare entries"""
    return (num_m_blocks * (I // 128) + 7) // 8 * 8 + CLAIM_COUNTERS
