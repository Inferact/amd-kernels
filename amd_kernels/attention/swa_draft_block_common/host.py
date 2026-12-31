# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Draft-block sliding-window attention over bf16 K / V pages: routes a call by (query heads, KV heads, head_dim),
read from q [rows, H, d] and the cache [pages, KV heads, page, 2 * head_dim], to the shape package (``_ROUTES``,
imported on the first call of its key)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes, Rows, first

_NAMES = ("heads", "kv_heads", "head_dim")
_PACKAGE = "amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k"
_ROUTES = Routes("swa_draft_block_bf16kv", {(8, 1, 128): _PACKAGE, (16, 2, 128): _PACKAGE}, _NAMES)
_OP = _ROUTES.op
_I32 = torch.int32
_WINDOW = 32768
# measured, graph replay, MI355X (the package's benchmark_draft_block.py)
_ROWS = {(8, 1, 128): Rows((1, 256)), (16, 2, 128): Rows((1, 256))}
# rows per request; (8, 1, 128) returns wrong softmax weights at 3 and 4 rows from 86 requests
_QL = {(8, 1, 128): (1, 2, 5, 6, 7, 8), (16, 2, 128): (1, 2, 3, 4, 5, 6, 7, 8)}


def _key(q, kv_cache):
    if kv_cache.dim() != 4 or q.dim() != 3:
        return None
    return (q.shape[1], kv_cache.shape[1], kv_cache.shape[3] // 2)


def swa_draft_block_bf16kv_shapes() -> frozenset[tuple[int, int, int]]:
    """The (query heads, KV heads, head_dim) with a kernel."""
    return _ROUTES.shapes()


def swa_draft_block_bf16kv(q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal, output):
    """Attention of every request's ``ql`` last positions (rows ``r * ql ..`` of ``q`` [reqs * ql, H, d] bf16) over
    its window ``p - window < k <= p`` (causal; else ``< seq_len``) of the bf16 paged cache into ``output`` (bf16
    like ``q``); query heads ``g * H / Hkv ..`` attend KV head g. Requests with ``seq_len < ql`` (graph padding)
    write nothing. Returns ``output``."""
    _ROUTES.package(_key(q, kv_cache)).swa_draft_block_bf16kv(
        q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal, output)
    return output


def swa_draft_block_bf16kv_blocker(q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal,
                                   output) -> str | None:
    """None when ``swa_draft_block_bf16kv`` serves this call, else why not (host metadata only)."""
    if not routes.available():
        return f"{_OP}: needs gfx950 with FlyDSL"
    key = _key(q, kv_cache)
    if key is None:
        return f"{_OP}: q {tuple(q.shape)} ([rows, H, d]), KV cache {tuple(kv_cache.shape)} (4-d)"
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    host = _ROUTES.package(key).host
    d = key[2]
    c = kv_cache
    reqs = seq_lens.shape[0]
    rows = _ROWS[key]
    return first(
        None if q.dtype == torch.bfloat16 and q.is_contiguous() and q.shape[2] == d
        else f"{_OP}: q {tuple(q.shape)} {q.dtype} (contiguous bf16 [rows, H, {d}])",
        None if c.dtype == torch.bfloat16 and c.stride(3) == 1 and c.stride(2) == 2 * d and c.shape[2] % 32 == 0
        else (f"{_OP}: KV cache {tuple(c.shape)} {c.dtype} stride {c.stride()} (bf16 [pages, KV heads, page, "
              f"{2 * d}], packed tokens, page a multiple of 32)"),
        None if ql in _QL[key] and q.shape[0] == reqs * ql
        else f"{_OP}: {q.shape[0]} rows for {reqs} requests of {ql} ({_QL[key]} each)",
        None if 0 < reqs <= host.MAX_REQS else f"{_OP}: {reqs} requests (1..{host.MAX_REQS})",
        None if window == _WINDOW else f"{_OP}: window {window} ({_WINDOW})",
        None if isinstance(causal, bool) else f"{_OP}: causal {causal!r} (a bool)",
        None if block_table.dtype == _I32 and block_table.dim() == 2 and block_table.stride(1) == 1
        and block_table.shape[0] >= reqs and seq_lens.dtype == _I32 and seq_lens.stride(0) == 1
        else f"{_OP}: block table {tuple(block_table.shape)} {block_table.dtype}, seq lens {seq_lens.dtype} (int32, "
             f"a row per request, unit last stride)",
        None if output.dtype == torch.bfloat16 and output.is_contiguous() and output.shape == q.shape
        else f"{_OP}: output {tuple(output.shape)} {output.dtype} (contiguous bf16 like q)",
        rows.blocker(_OP, reqs),
    )


def swa_draft_block_bf16kv_warm_up(device, heads: int, kv_heads: int, head_dim: int, ql: int, window: int,
                                   block_size: int, max_reqs: int, causal: bool = True) -> None:
    """Compile every variant a step of up to ``max_reqs`` requests reaches and allocate the partials (call before
    CUDA graph capture, once per (ql, window, page size, causality))."""
    _ROUTES.package((heads, kv_heads, head_dim)).warmup_swa_draft_block_bf16kv(
        device, ql, window, block_size, max_reqs, causal, kv_heads)
