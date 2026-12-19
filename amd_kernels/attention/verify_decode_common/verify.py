# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Speculative-verify attention of full-attention layers over e4m3 K / V pages: routes a call by (head_dim, query
heads per KV head), read from the cache [pages, KV heads, page, 2 * head_dim] and q, to the shape package
(``_ROUTES``, imported on the first call of its key)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes

_NAMES = ("head_dim", "heads_per_kv")
_ROUTES = Routes("verify_fp8kv", {(128, 8): "amd_kernels.attention.verify_fp8kv_gqa8_d128"}, _NAMES)
_OP = _ROUTES.op
_FP8 = (torch.uint8, torch.float8_e4m3fn)
_I32 = torch.int32


def _key(q, kv_cache):
    if kv_cache.dim() != 4 or q.dim() != 3:
        return None
    return (kv_cache.shape[3] // 2, q.shape[1] // max(kv_cache.shape[1], 1))


def verify_fp8kv_shapes() -> frozenset[tuple[int, int]]:
    """The (head_dim, query heads per KV head) with a kernel."""
    return _ROUTES.shapes()


def verify_fp8kv(q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, output):
    """Causal attention of every request's ``query_len`` last positions (rows ``r * query_len ..``) over its whole
    sequence into ``output`` (bf16 like ``q``); requests with ``seq_len < query_len`` (graph padding) write
    nothing. Returns ``output``."""
    _ROUTES.package(_key(q, kv_cache)).verify_fp8kv(
        q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, output
    )
    return output


def verify_fp8kv_blocker(q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale,
                         output) -> str | None:
    """None when ``verify_fp8kv`` serves this call, else why not (host checks only)."""
    if not routes.available():
        return f"{_OP}: needs gfx950 with FlyDSL"
    key = _key(q, kv_cache)
    if key is None:
        return f"{_OP}: q {tuple(q.shape)} ([rows, H, d]), KV cache {tuple(kv_cache.shape)} (4-d)"
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    pkg = _ROUTES.package(key)
    d = key[0]
    rows, heads = q.shape[0], q.shape[1]
    if (q.dtype != torch.bfloat16 or q.stride(2) != 1 or q.stride(1) != d or q.stride(0) < heads * d
            or q.stride(0) % 8 or q.data_ptr() % 16 or rows * q.stride(0) >= 1 << 31):
        return (f"{_OP}: q {tuple(q.shape)} {q.dtype} stride {q.stride()} (bf16, heads packed, non-overlapping 16-byte "
                f"aligned rows)")
    c = kv_cache
    if c.dtype not in _FP8 or c.stride(3) != 1 or c.stride(2) != 2 * d or c.shape[2] % pkg.CH:
        return (f"{_OP}: KV cache {tuple(c.shape)} {c.dtype} stride {c.stride()} (e4m3 [pages, KV heads, page, "
                f"{2 * d}], packed tokens, page a multiple of {pkg.CH})")
    if (seq_lens.ndim != 1 or block_table.ndim != 2
            or block_table.shape[0] < seq_lens.shape[0] or not block_table.shape[1]):
        return f"{_OP}: expected a vector of sequence lengths and one block table row per request"
    reqs = seq_lens.shape[0]
    if not 1 <= query_len <= pkg.MAX_QL or q.shape[0] != reqs * query_len:
        return f"{_OP}: {q.shape[0]} rows for {reqs} requests of {query_len} (1..{pkg.MAX_QL} each)"
    limit = pkg.max_requests(c.shape[1], query_len)
    if reqs > limit:
        return f"{_OP}: {reqs} requests (at most {limit})"
    for name, t in (("block table", block_table), ("seq lens", seq_lens)):
        if t.dtype != _I32 or t.stride(-1) != 1:
            return f"{_OP}: {name} {t.dtype} (int32, unit last stride)"
    if not (k_scale is not None and v_scale is not None and k_scale.dtype == v_scale.dtype == torch.float32):
        return f"{_OP}: the e4m3 cache needs fp32 k / v scales"
    if output.dtype != torch.bfloat16 or not output.is_contiguous() or output.shape != q.shape:
        return f"{_OP}: output {tuple(output.shape)} {output.dtype} (contiguous bf16, q's shape)"
    return None
