# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The indexer query RoPE + e4m3 quant + weight scaling: routes a call by (heads, head dim, rotary dim)."""

from amd_kernels.routes import Routes, check

_ROUTES = Routes("q_rope_fp8_quant",
                 {(32, 128, 64): "amd_kernels.indexer.q_rope_fp8_quant_h32_d128_rot64"},
                 ("heads", "head_dim", "rotary_dim"))


def _key(q, cos_sin_cache):
    return (q.shape[1], q.shape[2], cos_sin_cache.shape[1]) if q.dim() == 3 and cos_sin_cache.dim() == 2 else None


def q_rope_fp8_quant_shapes() -> frozenset:
    """(heads, head dim, rotary dim) keys."""
    return _ROUTES.shapes()


def q_rope_fp8_quant_blocker(q, positions, cos_sin_cache, weights, weights_scale, rot_start=0,
                             q_fp8=None, weights_out=None) -> str | None:
    """None when a package serves the indexer query RoPE + e4m3 quant of ``q`` [rows, heads, dim] bf16."""
    key = _key(q, cos_sin_cache)
    if key is None:
        return "q_rope_fp8_quant: q must be [rows, heads, dim], cos_sin_cache [positions, rot]"
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    if not _ROUTES.package(key).supports_q_rope_fp8_quant(q, positions, cos_sin_cache, weights, weights_scale, rot_start):
        return "q_rope_fp8_quant: the kernel does not take these inputs (dtype, layout, rot_start or device)"
    return None


def q_rope_fp8_quant(q, positions, cos_sin_cache, weights, weights_scale, rot_start=0, q_fp8=None, weights_out=None):
    """Indexer query RoPE + e4m3 quant + weight scaling in one launch; returns ``(q_fp8, weights_out)``."""
    check(q_rope_fp8_quant_blocker(q, positions, cos_sin_cache, weights, weights_scale, rot_start))
    return _ROUTES.package(_key(q, cos_sin_cache)).q_rope_fp8_quant(
        q, positions, cos_sin_cache, weights, weights_scale, rot_start, q_fp8, weights_out
    )
