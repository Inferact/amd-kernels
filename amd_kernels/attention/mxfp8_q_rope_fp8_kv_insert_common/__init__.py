# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Query projection with the query RoPE + e4m3 quant in its epilogue, and the KV RoPE + e4m3 cache insert."""

from .host import (
    Mxfp8QRopeFp8KvInsert,
    mxfp8_q_rope_fp8_kv_insert,
    mxfp8_q_rope_fp8_kv_insert_blocker,
    mxfp8_q_rope_fp8_kv_insert_shapes,
    prepare_mxfp8_q_rope_fp8_kv_insert,
)

__all__ = [
    "Mxfp8QRopeFp8KvInsert",
    "mxfp8_q_rope_fp8_kv_insert",
    "mxfp8_q_rope_fp8_kv_insert_blocker",
    "mxfp8_q_rope_fp8_kv_insert_shapes",
    "prepare_mxfp8_q_rope_fp8_kv_insert",
]
