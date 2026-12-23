# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sparse MLA decode over per-tensor e4m3 KV rows on gfx950 (FlyDSL): 64 query heads, latent 512 + RoPE 64 dims,
a sliding-window list and a top-k list per query row, bf16 latent output. The contract is ``reference.py``."""

from .host import sparse_mla_decode, supports_sparse_mla_decode

__all__ = ["sparse_mla_decode", "supports_sparse_mla_decode"]
