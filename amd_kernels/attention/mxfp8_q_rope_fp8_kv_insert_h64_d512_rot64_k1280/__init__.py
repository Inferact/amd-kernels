# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Query projection (MXFP8, N 32768 = 64 heads of 512, K 1280) with RoPE + e4m3 quant in its epilogue and the KV
RoPE + e4m3 cache insert, FlyDSL (gfx950), in one launch. The contract is ``reference.py``."""

from .host import (
    mxfp8_q_rope_fp8_kv_insert,
    plan,
    preshuffle_weight_scale,
    supports_mxfp8_q_rope_fp8_kv_insert,
)
from .reference import mxfp8_q_rope_fp8_kv_insert_ref

__all__ = [
    "mxfp8_q_rope_fp8_kv_insert",
    "mxfp8_q_rope_fp8_kv_insert_ref",
    "plan",
    "preshuffle_weight_scale",
    "supports_mxfp8_q_rope_fp8_kv_insert",
]
