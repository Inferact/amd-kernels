# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch contract of the query projection + RoPE + e4m3 quant with the KV RoPE + e4m3 cache insert.

The projection is ``gemm.mxfp8_common``'s MXFP8 GEMM: exact dequant of the E4M3 codes and E8M0 scales (activation
1 x 32 blocks, weight per row x 32), fp32 sums over K in increasing order, one rounding to bf16. The rest is
``rope_fp8_kv_insert_ref`` on that bf16 query: GPT-J RoPE on dims 448..511 of each 512-dim head in fp32 from the bf16
value (no bf16 rounding between RoPE and quant), times ``q_scale_inv``, clamped to +-448, e4m3 round-to-nearest-even;
the KV row likewise divided by ``kv_scale`` into its slot. Tolerance: the kernel's sums are the 16x16x128 scaled MFMA
chain over K, so the bf16 query matches this torch sum to an ulp at most and the e4m3 bytes to a code; the kernel's
bytes are bit for bit those of the GEMM's bf16 output followed by ``rope_fp8_kv_insert`` (the tests compare both).
"""

import torch

from amd_kernels.attention.rope_fp8_kv_insert_h64_d512_rot64.reference import rope_fp8_kv_insert_ref
from amd_kernels.gemm.mxfp8_common.reference import mxfp8_gemm_reference


def mxfp8_q_rope_fp8_kv_insert_ref(
    codes: torch.Tensor,  # [n, 1280] e4m3
    scale: torch.Tensor,  # [n, 40] E8M0 bytes, row-major
    weight: torch.Tensor,  # [32768, 1280] e4m3, row-major (checkpoint layout)
    weight_scale: torch.Tensor,  # [32768, 40] E8M0 bytes, row-major
    kv: torch.Tensor,  # [n, 512] bf16
    kv_cache: torch.Tensor,  # [pages, block_size, 512] e4m3
    slot_mapping: torch.Tensor,  # [n] int64
    positions: torch.Tensor,  # [n] int64
    cos_sin_cache: torch.Tensor,  # [rows, 64] fp32
    kv_scale: torch.Tensor,  # fp32 scalar
    q_scale_inv: torch.Tensor,  # fp32 scalar
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the e4m3 queries ``[n, 64, 512]`` and a copy of the cache with the KV rows inserted."""
    q = mxfp8_gemm_reference(codes, scale, weight, weight_scale).to(torch.bfloat16)
    return rope_fp8_kv_insert_ref(
        q.view(-1, 64, 512), kv, kv_cache, slot_mapping, positions, cos_sin_cache, kv_scale, q_scale_inv
    )
