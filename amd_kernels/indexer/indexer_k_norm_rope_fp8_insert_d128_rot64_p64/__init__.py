# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer key LayerNorm + interleaved RoPE + e4m3 page-cache insert (64-token preshuffled pages), FlyDSL (gfx950)."""

from .host import indexer_k_norm_rope_insert, supports_indexer_k_norm_rope_insert

__all__ = ["indexer_k_norm_rope_insert", "supports_indexer_k_norm_rope_insert"]
