# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host only: both sides of every route edge of the dense / source select (``host.streamed``) and of the streaming
select's workgroup width, and the warm-up row counts that reach each of them."""

from amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 import host


def test_route_edges():
    ctx, rows = host.SELECT_CTX_MAX, host.SELECT_ROWS
    assert not host.streamed(ctx, rows)
    assert not host.streamed(host.TOKEN_MAX_CTX, 1)
    assert host.streamed(ctx + 1, 1)
    assert host.streamed(ctx, rows + 1)
    assert host.streamed(host.MAX_ENTRIES, host.MAX_ROWS)
    assert host._stream_threads(1) == host._stream_threads(host.STREAM_WIDE_ROWS) == 512
    assert host._stream_threads(host.STREAM_WIDE_ROWS + 1) == host._stream_threads(host.MAX_ROWS) == 256
    assert host.TOKEN_MAX_CTX < host.SELECT_CTX_MAX < host.GATHER_CTX_MAX
    assert host.SELECT_ROWS < host.STREAM_WIDE_ROWS < host.MAX_ROWS


def test_warm_up_sizes_reach_every_route():
    for next_n in range(1, 9):
        sizes = host._sizes((next_n,))
        assert all(n % next_n == 0 and n <= host.MAX_ROWS for n in sizes), (next_n, sizes)
        assert sizes[0] <= host.SELECT_ROWS, (next_n, sizes)
        assert host.SELECT_ROWS < sizes[1] <= host.STREAM_WIDE_ROWS, (next_n, sizes)
        assert sizes[2] > host.STREAM_WIDE_ROWS, (next_n, sizes)
