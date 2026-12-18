# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""K norm + NeoX RoPE (all 128 dims) + bf16 K / V inserts of 128-dim heads, FlyDSL (gfx950):
``kv_norm_rope_insert_multilayer`` for the context rows' fused K / V projection that feeds every draft layer's cache.
The contract is ``reference.py``."""

import torch

ROTARY_DIM = 128


def rope_blocker(head_size: int, rotary_dim: int, neox: bool, cos_sin_cache: torch.Tensor) -> str | None:
    """Why a layer's RoPE does not fit these kernels (None: it fits): NeoX over all 128 dims of a 128-dim head, a
    contiguous bf16 cos | sin cache [rows, 128]."""
    if head_size != ROTARY_DIM or rotary_dim != ROTARY_DIM or not neox:
        return f"RoPE on {rotary_dim} of {head_size} dims{'' if neox else ', not NeoX'} (NeoX on 128 of 128)"
    c = cos_sin_cache
    if c.dtype != torch.bfloat16 or c.dim() != 2 or c.shape[1] != ROTARY_DIM or not c.is_contiguous():
        return f"cos / sin cache {tuple(c.shape)} {c.dtype} (contiguous bf16 [rows, {ROTARY_DIM}])"
    return None
