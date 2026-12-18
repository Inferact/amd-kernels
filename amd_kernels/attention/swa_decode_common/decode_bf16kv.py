# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sliding-window decode / verify attention over bf16 K / V pages: routes a call by (head_dim, query heads per KV
head), read from the cache [pages, KV heads, page, 2 * head_dim] and q, to the shape package (``_ROUTES``, imported on
the first call of its key)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes

_NAMES = ("head_dim", "heads_per_kv")
_ROUTES = Routes("swa_decode_bf16kv", {(128, 8): "amd_kernels.attention.swa_decode_bf16kv_gqa8_d128"}, _NAMES)
_I32 = torch.int32


def _key(q, kv_cache):
    if kv_cache.dim() != 4 or q.dim() != 3:
        return None
    return (kv_cache.shape[3] // 2, q.shape[1] // max(kv_cache.shape[1], 1))


def swa_decode_bf16kv_shapes() -> frozenset[tuple[int, int]]:
    """The (head_dim, query heads per KV head) with a kernel."""
    return _ROUTES.shapes()


def swa_decode_bf16kv_layer_blocker(head_dim: int, num_heads: int, num_kv_heads: int, window: int | None) -> str | None:
    """None when a sliding-window layer (this rank's heads, its window) fits a kernel of this op: a load-time check."""
    key = (head_dim, num_heads // num_kv_heads if num_kv_heads else 0)
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    reason = _ROUTES.package(key).layer_blocker(head_dim, num_heads, num_kv_heads, window)
    return None if reason is None else f"{_ROUTES.op}: {reason}"


def swa_decode_bf16kv(q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal,
                      output=None):
    """Attention of each request's last rows of ``q`` [rows, H, head_dim] bf16 over its window of the bf16 paged
    cache, into ``output`` (allocated when None; returned)."""
    return _ROUTES.package(_key(q, kv_cache)).swa_decode_bf16kv(
        q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal, output)


def swa_decode_bf16kv_blocker(q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window,
                              causal, output=None) -> str | None:
    """None when ``swa_decode_bf16kv`` serves this call, else why not (host checks only)."""
    op = _ROUTES.op
    if not routes.available():
        return f"{op}: needs gfx950 with FlyDSL"
    key = _key(q, kv_cache)
    if key is None:
        return f"{op}: q {tuple(q.shape)} ([rows, H, d]), KV cache {tuple(kv_cache.shape)} (4-d)"
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    pkg = _ROUTES.package(key)
    if q.dtype != torch.bfloat16 or q.stride(2) != 1 or q.stride(1) != key[0] or q.shape[2] != key[0]:
        return f"{op}: q {tuple(q.shape)} {q.dtype} stride {q.stride()} (bf16, heads packed, any row stride)"
    c = kv_cache
    if c.dtype != torch.bfloat16 or c.stride(3) != 1 or c.stride(2) != 2 * key[0] or c.shape[2] % 32:
        return (f"{op}: KV cache {tuple(c.shape)} {c.dtype} stride {c.stride()} (bf16 [pages, KV heads, page, "
                f"{2 * key[0]}], packed tokens, page a multiple of 32)")
    if not isinstance(causal, bool) or not 1 <= max_query_len <= pkg.MAX_QL:
        return f"{op}: max_query_len {max_query_len}, causal {causal!r} (1..{pkg.MAX_QL}, a bool)"
    if not 0 < window <= pkg.MAX_WINDOW:
        return f"{op}: window {window} (1..{pkg.MAX_WINDOW})"
    for name, t in (("block table", block_table), ("seq lens", seq_lens), ("query start loc", query_start_loc)):
        if t.dtype != _I32 or t.stride(-1) != 1:
            return f"{op}: {name} {t.dtype} (int32, unit last stride)"
    if output is not None and (output.dtype != torch.bfloat16 or not output.is_contiguous()
                               or output.shape != q.shape):
        return f"{op}: output {tuple(output.shape)} {output.dtype} (contiguous bf16 like q)"
    return None
