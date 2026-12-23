# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The indexer key LayerNorm + RoPE + e4m3 page-cache insert: routes a call by (dim, rotary dim, page rows)."""

from amd_kernels.routes import Routes, check

_ROUTES = Routes("indexer_k_norm_rope_insert",
                 {(128, 64, 64): "amd_kernels.indexer.indexer_k_norm_rope_fp8_insert_d128_rot64_p64"},
                 ("head_dim", "rotary_dim", "page_rows"))


def _key(k, cos_sin_cache, cache):
    if k.dim() != 2 or cos_sin_cache.dim() != 2 or cache.dim() != 3:
        return None
    return (k.shape[1], cos_sin_cache.shape[1], cache.shape[1])


def indexer_k_norm_rope_insert_shapes() -> frozenset:
    """(head dim, rotary dim, page rows) keys."""
    return _ROUTES.shapes()


def indexer_k_norm_rope_insert_blocker(k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache,
                                       rot_start=0) -> str | None:
    """None when a package serves the norm/RoPE/e4m3 insert of ``k`` [tokens, dim] bf16 into the page cache."""
    key = _key(k, cos_sin_cache, cache)
    if key is None:
        return "indexer_k_norm_rope_insert: k must be [tokens, dim], cos_sin_cache [positions, rot], cache [pages, rows, 132]"
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    if not _ROUTES.package(key).supports_indexer_k_norm_rope_insert(
        k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start
    ):
        return "indexer_k_norm_rope_insert: the kernel does not take these inputs (dtype, layout, rot_start or device)"
    return None


def indexer_k_norm_rope_insert(k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache,
                               rot_start=0):
    """Writes the normed, RoPE'd, e4m3-quantized index keys into ``cache`` in place; returns ``cache``."""
    check(indexer_k_norm_rope_insert_blocker(
        k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start
    ))
    return _ROUTES.package(_key(k, cos_sin_cache, cache)).indexer_k_norm_rope_insert(
        k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start
    )
