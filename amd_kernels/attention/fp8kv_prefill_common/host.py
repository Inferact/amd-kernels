# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Causal prefill attention over a paged e4m3 KV cache: routes a call by (query dtype, head_dim, query heads per KV
head, page size), read from q [T, H, d] and the layer's cache [pages, KV heads, page, 2 * d], to the shape package
(``_ROUTES``, imported on the first call of its key).

bf16 queries (the served precision) go to the BF16-MFMA kernel; e4m3 queries (the caller quantized them, a precision
change the model's tolerance must allow) to the FP8-MFMA kernel."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes, first

_NAMES = ("q_dtype", "head_dim", "heads_per_kv", "page_size")
_ROUTES = Routes(
    "fp8kv_prefill",
    {
        ("bf16", 128, 8, 32): "amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32",
        ("e4m3", 128, 8, 32): "amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32",
    },
    _NAMES,
)
_OP = _ROUTES.op
_FP8 = (torch.uint8, torch.float8_e4m3fn)
_I32 = torch.int32
_QDTYPES = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "e4m3"}


def _key(q, kv_cache):
    if kv_cache.dim() != 4 or q.dim() != 3 or kv_cache.shape[1] == 0:
        return None
    return (_QDTYPES.get(q.dtype, str(q.dtype)), kv_cache.shape[3] // 2, q.shape[1] // kv_cache.shape[1],
            kv_cache.shape[2])


def fp8kv_prefill_shapes() -> frozenset[tuple[str, int, int, int]]:
    """The (query dtype, head_dim, query heads per KV head, page size) with a kernel."""
    return _ROUTES.shapes()


def fp8kv_prefill(q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q, max_seqlen_kv, out, q_descale,
                  k_descale, v_descale, softmax_scale, *, k_new=None, v_new=None, seq_lens_host=None, k_norm=0.0):
    """Causal attention of the packed new tokens ``q`` (bf16, or e4m3 with ``q_descale``; [T, H, d]) over their
    sequences' paged caches (prefix, and the new tokens themselves) into ``out`` (bf16 [T, H, d]).

    ``k_new`` / ``v_new`` (bf16 [T, Hkv, d], packed like ``q``, any token stride): the new tokens' own K/V; the new
    tokens then attend to these and only the prefix is read from the cache. Without them the new tokens' K/V are
    read back from the cache (already inserted).

    ``seq_lens_host`` (optional): host copies ``(new tokens, KV lengths)`` of every sequence, the values of
    ``cu_seqlens_q`` and ``seq_lens``; the package may then plan the launches per sequence.

    ``k_norm`` (optional): a limit on the L2 norm of every key row (cached, descaled, or new); the bf16 package then
    skips its softmax's overflow guard where the limit rules an overflow out. A limit that is too small can overflow."""
    kw = {} if k_new is None else dict(k_new=k_new, v_new=v_new)
    if seq_lens_host is not None:
        kw["seq_lens_host"] = seq_lens_host
    if k_norm and q.dtype == torch.bfloat16:
        kw["k_norm"] = k_norm
    return _ROUTES.package(_key(q, kv_cache)).fp8kv_prefill(
        q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q, max_seqlen_kv, out, q_descale, k_descale,
        v_descale, softmax_scale, **kw)


def _new_kv_blocker(q, k_new, v_new):
    if k_new is None and v_new is None:
        return None
    if k_new is None or v_new is None:
        return f"{_OP}: k_new and v_new go together"
    if q.dtype != torch.bfloat16:
        return f"{_OP}: k_new / v_new with bf16 queries only"
    for name, t in (("k_new", k_new), ("v_new", v_new)):
        if (t.dtype != torch.bfloat16 or t.dim() != 3 or t.shape[0] != q.shape[0] or t.shape[1] != 1
                or t.shape[2] != q.shape[2] or t.stride(2) != 1 or t.stride(0) < t.shape[2] or t.stride(0) % 8 or t.data_ptr() % 16):
            return (f"{_OP}: {name} {tuple(t.shape)} {t.dtype} stride {t.stride()} (bf16 [T, 1, d], unit dim stride, "
                    "16-byte aligned rows)")
    return None


def fp8kv_prefill_blocker(q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q, max_seqlen_kv, out,
                          q_descale=None, k_descale=None, v_descale=None, softmax_scale=None, *, k_new=None,
                          v_new=None, seq_lens_host=None, k_norm=0.0) -> str | None:
    """None when ``fp8kv_prefill`` serves this call, else why not (host metadata only)."""
    if not routes.available():
        return f"{_OP}: needs gfx950 with FlyDSL"
    key = _key(q, kv_cache)
    if key is None:
        return f"{_OP}: q {tuple(q.shape)} ([T, H, d]), KV cache {tuple(kv_cache.shape)} ([pages, Hkv, page, 2d])"
    c = kv_cache
    bf16 = q.dtype == torch.bfloat16
    return first(
        _ROUTES.blocker(key),
        None if q.is_contiguous() else f"{_OP}: q not contiguous",
        None if (q_descale is None) == bf16 else f"{_OP}: q_descale goes with e4m3 queries only",
        None if c.shape[1] == 1 else f"{_OP}: {c.shape[1]} KV heads per rank (1)",
        None if c.dtype in _FP8 and c.stride(3) == 1 and c.stride(2) == c.shape[3] and c.stride(1) == c.shape[2]
        * c.shape[3] else f"{_OP}: KV cache {c.dtype} stride {c.stride()} (e4m3, dense pages)",
        None if out.dtype == torch.bfloat16 and out.is_contiguous() and out.shape == q.shape
        else f"{_OP}: out {tuple(out.shape)} {out.dtype} (contiguous bf16 like q)",
        None if block_table.dtype == _I32 and block_table.stride(1) == 1 else f"{_OP}: block table {block_table.dtype}",
        None if cu_seqlens_q.dtype == _I32 and seq_lens.dtype == _I32 else f"{_OP}: int32 cu_seqlens_q / seq_lens",
        None if cu_seqlens_q.numel() == block_table.shape[0] + 1 == seq_lens.numel() + 1
        else f"{_OP}: {cu_seqlens_q.numel()} offsets for {block_table.shape[0]} block-table rows",
        _new_kv_blocker(q, k_new, v_new),
    )


def fp8kv_prefill_warm_up(device, q_dtype="bf16", head_dim=128, heads_per_kv=8, page_size=32) -> None:
    """Compile every variant of the shape package (call once at load)."""
    _ROUTES.package((q_dtype, head_dim, heads_per_kv, page_size)).warm_up(device)
