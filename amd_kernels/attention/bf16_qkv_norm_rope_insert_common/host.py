# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""An attention layer's prologue from its normed bf16 input: the QKV projection, per-head q / k RMS norm (fp32
weights), interleaved RoPE (sliding layers) and the K / V insert, one launch. Routes a call by the (N, K) of its
packed weight to the shape package (``_ROUTES``, imported on the first call of its key)."""

import torch

from amd_kernels import routes
from amd_kernels.routes import Routes, first

_ROUTES = Routes("bf16_qkv_norm_rope_insert",
                 {(1280, 8192): "amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128"}, ("n", "k"))
_OP = _ROUTES.op
_D = 128


def bf16_qkv_norm_rope_insert_shapes() -> frozenset[tuple[int, int]]:
    """The (N, K) of the QKV weights with a kernel."""
    return _ROUTES.shapes()


def pack_bf16_qkv_weight(w: torch.Tensor) -> torch.Tensor:
    """The load-time layout of a [N, K] bf16 QKV weight (a permutation of its bytes); the caller replaces the
    parameter with it once, before graph capture."""
    return _ROUTES.package(tuple(w.shape)).pack_weight(w)


def bf16_qkv_norm_rope_insert(x, w_packed, out, positions, slot_mapping, cos_sin_cache, q_norm_weight, k_norm_weight,
                              eps, k_cache, v_cache, k_scale, v_scale, *, sliding: bool):
    """out [M, N] bf16 = q / k / v after norm (q, k) and RoPE (``sliding``) of x @ W^T; K / V of the rows with a slot
    (slot >= 0, row < len(slot_mapping)) inserted into ``k_cache`` / ``v_cache`` (the routed package's
    ``qkv_norm_rope_insert``). Calls that share the package's workspace (one per device and stream; a graph uses its
    capture stream's) must not overlap."""
    return _ROUTES.package(tuple(w_packed.shape)).qkv_norm_rope_insert(
        x, w_packed, out, positions, slot_mapping, cos_sin_cache, q_norm_weight, k_norm_weight, eps, k_cache,
        v_cache, k_scale, v_scale, sliding=sliding)


def _cache_reason(k_cache, v_cache, k_scale, v_scale, sliding):
    want = torch.bfloat16 if sliding else torch.float8_e4m3fn
    if (k_cache.dtype != want or v_cache.dtype != want or k_cache.dim() != 4 or k_cache.shape[2:] != (1, _D)
            or k_cache.stride() != v_cache.stride() or k_cache.stride(-1) != 1):
        return (f"{_OP}: caches {tuple(k_cache.shape)} {k_cache.dtype} / {v_cache.dtype} strides {k_cache.stride()} "
                f"/ {v_cache.stride()} ({want} [blocks, block, 1, {_D}] views with equal strides)")
    if k_cache.shape[1] not in (16, 32, 64, 128):
        return f"{_OP}: block size {k_cache.shape[1]} (16, 32, 64 or 128)"
    for s in (k_scale, v_scale):
        if s is None or s.dtype != torch.float32 or s.numel() != 1:
            return f"{_OP}: k / v scales must be fp32 scalars"
    return None


def bf16_qkv_norm_rope_insert_blocker(x, w_packed, out, positions, slot_mapping, cos_sin_cache, q_norm_weight,
                                      k_norm_weight, eps, k_cache, v_cache, k_scale, v_scale, *,
                                      sliding: bool) -> str | None:
    """None when ``bf16_qkv_norm_rope_insert`` serves this call, else why not (host metadata only)."""
    if not routes.available():
        return f"{_OP}: needs gfx950 with FlyDSL"
    key = tuple(w_packed.shape)
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    pkg = _ROUTES.package(key)
    m = x.shape[0] if x.dim() == 2 else -1
    return first(
        None if x.dim() == 2 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == key[1]
        else f"{_OP}: x {tuple(x.shape)} {x.dtype} (contiguous bf16 [m, {key[1]}])",
        None if m <= pkg.MAX_ROWS else f"{_OP}: {m} rows (at most {pkg.MAX_ROWS})",
        None if out.dtype == torch.bfloat16 and out.is_contiguous() and tuple(out.shape) == (m, key[0])
        else f"{_OP}: out {tuple(out.shape)} {out.dtype} (contiguous bf16 [{m}, {key[0]}])",
        None if positions.dtype == torch.int64 and positions.is_contiguous() and positions.shape[0] >= m
        else f"{_OP}: positions {tuple(positions.shape)} {positions.dtype} (contiguous int64 [>= {m}])",
        None if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else f"{_OP}: slot mapping {slot_mapping.dtype} (contiguous int64)",
        None if all(w.dtype == torch.float32 and w.numel() == _D and w.is_contiguous()
                    for w in (q_norm_weight, k_norm_weight))
        else f"{_OP}: q / k norm weights must be contiguous fp32 [{_D}]",
        None if not sliding or (cos_sin_cache is not None and cos_sin_cache.dtype == torch.float32
                                and cos_sin_cache.dim() == 2 and cos_sin_cache.shape[1] == _D
                                and cos_sin_cache.is_contiguous())
        else f"{_OP}: cos / sin cache must be contiguous fp32 [positions, {_D}] (cos | sin)",
        _cache_reason(k_cache, v_cache, k_scale, v_scale, sliding),
    )
