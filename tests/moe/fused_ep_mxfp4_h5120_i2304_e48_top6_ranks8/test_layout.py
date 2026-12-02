# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The capacity (``tm``, tokens per rank) arithmetic of the fused expert-parallel MoE, no GPU: pool layout, worst-case
block and scratch sizes, the dispatch workgroup count and chunk loop (8 tokens, ``8 * 6 <= 64`` route ids per chunk) and
the 32-bit offset limits. The default capacity 1024 uses 128 dispatch workgroups in one unrolled pass; above 1280 tokens
256 workgroups, and above 2560 each runs a runtime loop of chunks."""

import importlib.util
import pathlib

import pytest

# layout.py imports nothing: load it by path so the test needs neither FlyDSL nor torch (the package __init__ does)
_PATH = pathlib.Path(__file__).resolve().parents[3] / "amd_kernels/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/layout.py"
_spec = importlib.util.spec_from_file_location("fused_ep_layout", _PATH)
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

H, I, TOPK = 5120, 2304, 6


def test_default_capacity_layout():
    """The default capacity: the offsets spelled out (42 MB of rows, 63 MB of inbox at 8 ranks)."""
    assert L.TM == 1024 and L.dispatch_nd(1024) == 128
    lay = L.pool_layout(8, 49)
    assert lay["rx"] == 0 and lay["rxs"] == 8 * 1024 * H
    assert lay["meta"] == lay["rxs"] + (8 * 1024 * (H // 32) + 4095) // 4096 * 4096
    assert lay["slots"] == lay["meta"] + (49 * 8 * 1024 * 8 + 4095) // 4096 * 4096
    assert lay["total"] == lay["slots"] + 1024 * TOPK * H * 2
    assert lay == L.pool_layout(8, 49, 1024)
    assert L.max_blocks(8, 128, 49) == 8 * 1024 * 6 // 128 + 49 == 433
    assert L.max_blocks(8, 16, 48) == L.max_blocks(8, 16, 48, 1024)


def test_pool_layout_is_aligned_and_ordered():
    for tm in (1024, 2048, 2560):
        for world, epr in ((2, 1), (8, 48), (8, 63)):
            lay = L.pool_layout(world, epr, tm)
            assert lay["rx"] < lay["rxs"] < lay["meta"] < lay["slots"] < lay["total"]
            assert lay["meta"] % 4096 == 0 and lay["slots"] % 4096 == 0
            assert lay["total"] - lay["slots"] == tm * TOPK * H * 2


def test_2048_sizes():
    lay = L.pool_layout(8, 49, 2048)
    assert lay["rxs"] == 8 * 2048 * H  # 84 MB of rows
    assert lay["total"] - lay["slots"] == 2048 * 6 * H * 2  # 126 MB inbox
    assert L.max_blocks(8, 128, 49, 2048) == 8 * 2048 * 6 // 128 + 49 == 817
    assert L.scratch_rows(8, 49, 2048) == 817 * 128 == 104576
    assert L.scratch_rows(8, 49, 2048) * I < 2**31  # 241 MB of q


def test_dispatch_workgroup_count():
    assert L.max_tok(1024, 128) == 8 and L.max_tok(2048, 256) == 8 and L.max_tok(2048, 128) == 16
    assert [L.dispatch_nd(tm) for tm in (16, 1024, 1280)] == [128, 128, 128]
    assert [L.dispatch_nd(tm) for tm in (1281, 2048, 2560, 16384)] == [256, 256, 256, 256]
    # one unrolled pass (the default capacity's code) up to 10 tokens per workgroup, then a loop of 8-token chunks
    assert [L.dispatch_chunks(tm) for tm in (1024, 2048, 2560, 2561, 4096, 16384)] == [1, 1, 1, 2, 2, 8]
    assert L.DISPATCH_CHUNK * TOPK <= L.DISPATCH_IDS


@pytest.mark.parametrize("tm,nd", [(1024, 128), (2048, 256), (4096, 256), (16384, 256), (16384, 128), (2561, 256)])
@pytest.mark.parametrize("m", [0, 1, 7, 8, 9, 255, 256, 257, 1000, 2048, 2561, 16383, 16384])
def test_dispatch_chunks_cover_every_token_once(tm, nd, m):
    """The kernel's per-workgroup chunk arithmetic (mirrored by ``dispatch_chunks_of``): every token of ``m <= tm``
    belongs to exactly one chunk of at most 8 tokens, chunks stay inside their workgroup's ``ceil(m / nd)`` tokens."""
    if m > tm:
        return
    seen = []
    tc = (m + nd - 1) // nd
    for bid in range(nd):
        chunks = L.dispatch_chunks_of(bid, m, nd)
        assert len(chunks) <= -(-tc // L.DISPATCH_CHUNK)
        for t0, n in chunks:
            assert 1 <= n <= L.DISPATCH_CHUNK and bid * tc <= t0 and t0 + n <= min((bid + 1) * tc, m)
            seen += range(t0, t0 + n)
    assert sorted(seen) == list(range(m))


def test_chunk_plan_is_the_same_call_count_on_every_rank():
    """The gate decides from the data-parallel maximum: every rank makes the same number of calls."""
    cap = 16384
    rows = [16384, 1, 0, 4096, 8192, 512, 100, 16383]
    plans = [L.chunk_plan(m, max(rows), cap) for m in rows]
    assert {len(p) for p in plans} == {1} and all(p[0][2] == 16384 for p in plans)
    assert L.chunk_plan(0, 0, cap) == []  # nobody has rows: no call anywhere
    # above the capacity the step splits evenly (the ranks' own sizes do not matter), a rank with fewer rows idles
    rows = [32768, 20000, 0, 16385, 5, 1, 32767, 16384]
    plans = [L.chunk_plan(m, max(rows), cap) for m in rows]
    assert {len(p) for p in plans} == {2}
    assert plans[0] == [(0, 16384, 16384), (16384, 32768, 16384)]
    assert plans[2] == [(0, 0, 16384), (0, 0, 16384)] and plans[4][1] == (5, 5, 16384)
    for m, p in zip(rows, plans):
        assert p[0][0] == 0 and p[-1][1] == m and all(h - l <= cap for l, h, _ in p)
        assert all(a[1] == b[0] for a, b in zip(p, p[1:]))
    assert L.chunk_plan(100, 40000, cap)[0][2] == 13334 and len(L.chunk_plan(100, 40000, cap)) == 3  # 3 x 13334 balanced
    with pytest.raises(AssertionError):
        L.chunk_plan(5, 4, cap)


@pytest.mark.parametrize("world,epr", [(2, 48), (4, 63), (8, 1), (8, 48), (8, 49), (8, 56), (8, 63)])
@pytest.mark.parametrize("tm", [1024, 2048, 2560, 4096, 8192, 16384])
def test_validate_accepts_supported_capacities(world, epr, tm):
    L.validate(world, epr, tm)
    L.validate(world, epr, tm, L.dispatch_nd(tm), 256)


def test_validate_rejects():
    with pytest.raises(AssertionError, match="nd 256 > nw 128"):
        L.validate(8, 48, 2048, 256, 128)
    with pytest.raises(AssertionError, match="multiple of 16"):
        L.validate(8, 48, 2048, 250, 256)
    with pytest.raises(AssertionError, match="epr"):
        L.validate(8, 64, 1024)
    with pytest.raises(AssertionError, match="multiple of 16"):
        L.validate(8, 48, 1000)
    with pytest.raises(AssertionError, match="world"):
        L.validate(3, 48, 1024)
    with pytest.raises(AssertionError, match="scratch"):
        L.validate(8, 63, 20480)  # 6.1e9 / 2304 rows: the scratch passes 2^31 bytes before anything else


def test_32bit_limits_and_row_bits():
    # large capacities (the M2 target 16384 with a runtime dispatch loop) are limited by the scratch, then the row bits
    assert L.scratch_rows(8, 63, 16384) * I < 2**31  # 1.83e9 of 2.147e9: 85 % of the limit
    assert L.scratch_rows(8, 63, 20480) * I >= 2**31
    assert 8 * 16384 <= 1 << L.ROW_BITS < 8 * 2097153
    assert L.max_tok(2560, 256) * TOPK == 60
    assert L.max_blocks(8, 128, 63, 16384) == 6207 and L.scratch_rows(8, 63, 16384) == 794496
    assert L.scratch_rows(8, 49, 16384) == 792704
    assert L.pool_layout(8, 49, 16384)["total"] < 1.8e9  # 1.75 GB


def test_validate_headroom_guards_fire(monkeypatch):
    """The offset asserts are real: shrink the limit below the 2048 sizes and each of them reports its quantity."""
    monkeypatch.setattr(L, "INT32", 2**26)  # 67 MB: below the 84 MB arena of 8 x 2048 rows
    with pytest.raises(AssertionError, match="arena bytes"):
        L.validate(8, 48, 2048)
    monkeypatch.setattr(L, "INT32", 2**27)  # arena (84 MB) and inbox (126 MB) fit, the 241 MB scratch does not
    with pytest.raises(AssertionError, match="scratch"):
        L.validate(8, 48, 2048)
    monkeypatch.setattr(L, "ROW_BITS", 13)  # 8192 arena rows < 8 * 2048
    monkeypatch.setattr(L, "INT32", 2**31)
    with pytest.raises(AssertionError, match="route record"):
        L.validate(8, 48, 2048)
