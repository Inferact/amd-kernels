# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The GLM-5.4 prefill indexer: FP8 logits of ragged rows over staged contiguous keys, and the exact per-row top-2048
over each row's key window (reusing the dtype-agnostic FP32 logits top-2048 package)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes, check

_SCORE_ROUTES = Routes("fp8_prefill_score", {(32, 128): "amd_kernels.indexer.fp8_prefill_score_d128_h32"},
                       ("heads", "d"))
_TOPK_ROUTES = Routes("fp8_prefill_topk", {(2048,): "amd_kernels.indexer.mxfp4_prefill_topk_d128_h32_top2048"},
                      ("topk",))
_MAX_OUT_BYTES = 0x7FFFFFF0


def _score_key(q_codes):
    return (q_codes.shape[1], q_codes.shape[2]) if q_codes.ndim == 3 else None


def _no_kernel(table, key, what) -> str:
    if key is None:
        return f"{table.op}: no kernel for {what} (covered: {sorted(table.hosts)})"
    return table.blocker(key)


def _score_route(q_codes):
    key = _score_key(q_codes)
    if key not in _SCORE_ROUTES.hosts:
        raise ValueError(_no_kernel(_SCORE_ROUTES, key, "this q_codes rank"))
    return _SCORE_ROUTES.package(key)


def fp8_prefill_score(q_codes, weights, k_codes, k_scale, ks, ke, out):
    """The logits of every row's key window ``[ks, ke)`` into ``out`` (the routed package's ``score_rows``)."""
    return _score_route(q_codes).score_rows(q_codes, weights, k_codes, k_scale, ks, ke, out)


def fp8_prefill_score_shapes() -> frozenset:
    """The covered (heads, d)."""
    return _SCORE_ROUTES.shapes()


def fp8_prefill_score_blocker(q_codes, weights, k_codes, k_scale, ks, ke, out) -> str | None:
    """None when ``fp8_prefill_score`` serves this call, else why not (host checks only)."""
    op = _SCORE_ROUTES.op
    if not routes.available():
        return f"{op}: needs gfx950 with FlyDSL"
    key = _score_key(q_codes)
    if key not in _SCORE_ROUTES.hosts:
        return _no_kernel(_SCORE_ROUTES, key, "this q_codes rank")
    heads, d = key
    rows = q_codes.shape[0]
    if (q_codes.dtype not in (torch.float8_e4m3fn, torch.uint8) or not q_codes.is_contiguous()
            or q_codes.shape[1:] != (heads, d)):
        return f"{op}: q_codes must be contiguous float8_e4m3fn [rows, {heads}, {d}]"
    if weights.dtype != torch.float32 or weights.shape != (rows, heads) or not weights.is_contiguous():
        return f"{op}: weights must be contiguous fp32 [rows, {heads}]"
    tokens = k_codes.shape[0] if k_codes.ndim == 2 else -1
    if (k_codes.ndim != 2 or k_codes.shape[1] != d or k_codes.dtype not in (torch.float8_e4m3fn, torch.uint8)
            or not k_codes.is_contiguous()):
        return f"{op}: k_codes must be contiguous float8_e4m3fn [tokens, {d}]"
    if k_scale.dtype != torch.float32 or k_scale.shape != (tokens,) or not k_scale.is_contiguous():
        return f"{op}: k_scale must be contiguous fp32 [tokens]"
    if (ks.dtype != torch.int32 or ke.dtype != torch.int32 or ks.shape != (rows,) or ke.shape != (rows,)
            or not ks.is_contiguous() or not ke.is_contiguous()):
        return f"{op}: ks and ke must be contiguous int32 [rows]"
    if out.dtype != torch.float32 or out.ndim != 2 or out.stride(1) != 1:
        return f"{op}: out must be fp32 [rows, width] with unit column stride"
    if rows and (out.shape[0] != rows or out.shape[1] < tokens):
        return f"{op}: out must be [rows, >= tokens]"
    if out.numel() * 4 > _MAX_OUT_BYTES:
        return f"{op}: logits of {out.numel() * 4} bytes (the kernel takes <= {_MAX_OUT_BYTES})"
    operands = (q_codes, weights, k_codes, k_scale, ks, ke)
    device = out.device
    if device.type == "cpu" or any(t.device != device for t in operands):
        return f"{op}: operands must be on one GPU"
    return None


def _topk_key(out):
    return (out.shape[1],) if out.ndim == 2 else None


def _topk_route(out):
    key = _topk_key(out)
    if key not in _TOPK_ROUTES.hosts:
        raise ValueError(_no_kernel(_TOPK_ROUTES, key, "this out rank"))
    return _TOPK_ROUTES.package(key)


def fp8_prefill_topk(logits, ks, ke, out, order=None):
    """The window-relative positions of every row's top-2048 logits of ``[ks, ke)`` into ``out``."""
    return _topk_route(out).topk_rows(logits, ks, ke, out, **({"order": order} if order is not None else {}))


def fp8_prefill_topk_shapes() -> frozenset:
    """The covered (top-k,)."""
    return _TOPK_ROUTES.shapes()


def fp8_prefill_topk_blocker(logits, ks, ke, out, order=None) -> str | None:
    """None when ``fp8_prefill_topk`` serves this call, else why not (host checks only)."""
    op = _TOPK_ROUTES.op
    if not routes.available():
        return f"{op}: needs gfx950 with FlyDSL"
    key = _topk_key(out)
    if key not in _TOPK_ROUTES.hosts:
        return _no_kernel(_TOPK_ROUTES, key, "this out rank")
    if logits.ndim != 2 or logits.dtype != torch.float32 or logits.stride(1) != 1 or logits.stride(0) % 4:
        return f"{op}: logits must be fp32 [rows, width], unit column stride, row stride a multiple of 4"
    if logits.data_ptr() % 16:
        return f"{op}: logits must be 16-byte aligned"
    rows = logits.shape[0]
    if (ks.dtype != torch.int32 or ke.dtype != torch.int32 or ks.shape != (rows,) or ke.shape != (rows,)
            or not ks.is_contiguous() or not ke.is_contiguous()):
        return f"{op}: ks and ke must be contiguous int32 [rows]"
    if out.dtype != torch.int32 or out.shape[0] != rows or out.stride(1) != 1:
        return f"{op}: out must be int32 [rows, {key[0]}] with unit column stride"
    if order is not None and (order.dtype != torch.int32 or order.shape != (rows,) or not order.is_contiguous()):
        return f"{op}: order must be contiguous int32 [rows]"
    operands = (logits, ks, ke) if order is None else (logits, ks, ke, order)
    device = out.device
    if device.type == "cpu" or any(t.device != device for t in operands):
        return f"{op}: operands must be on one GPU"
    return None


def prefill_topk_workspace_bytes(rows: int, width: int, *, topk: int) -> int:
    """Scratch bytes of one ``fp8_prefill_topk`` call over ``rows`` rows of ``width`` logits."""
    return _TOPK_ROUTES.package((topk,)).workspace_bytes(rows, width)
