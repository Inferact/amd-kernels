# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The GLM-5.4 DSA indexer's FP8 ops, one entry each, routed by shape to the indexer shape packages: query RoPE + e4m3
quant and weight scaling (``q_rope``), key LayerNorm + RoPE + e4m3 page-cache insert (``insert``), decode paged score +
top-2048 (``paged``), prefill score and top-2048 (``prefill``). An uncovered call gets a reason from ``*_blocker``."""

from amd_kernels.indexer.mxfp4_indexer_common.device import available

from .insert import indexer_k_norm_rope_insert, indexer_k_norm_rope_insert_blocker, indexer_k_norm_rope_insert_shapes
from .paged import (
    fp8_paged_score_topk,
    fp8_paged_score_topk_blocker,
    fp8_paged_score_topk_kernel,
    fp8_paged_score_topk_shapes,
    paged_score_topk_preallocate,
    paged_score_topk_prefer,
    paged_score_topk_reset_counts,
)
from .prefill import (
    fp8_prefill_score,
    fp8_prefill_score_blocker,
    fp8_prefill_score_shapes,
    fp8_prefill_topk,
    fp8_prefill_topk_blocker,
    fp8_prefill_topk_shapes,
    prefill_topk_workspace_bytes,
)
from .q_rope import q_rope_fp8_quant, q_rope_fp8_quant_blocker, q_rope_fp8_quant_shapes

# Unique top-level names: the MXFP4 family also exports paged_score_topk_*
# and is star-imported after this module by amd_kernels.indexer.
fp8_paged_score_topk_preallocate = paged_score_topk_preallocate
fp8_paged_score_topk_prefer = paged_score_topk_prefer
fp8_paged_score_topk_reset_counts = paged_score_topk_reset_counts

__all__ = [
    "available",
    "fp8_paged_score_topk",
    "fp8_paged_score_topk_blocker",
    "fp8_paged_score_topk_kernel",
    "fp8_paged_score_topk_shapes",
    "fp8_paged_score_topk_preallocate",
    "fp8_paged_score_topk_prefer",
    "fp8_paged_score_topk_reset_counts",
    "fp8_prefill_score",
    "fp8_prefill_score_blocker",
    "fp8_prefill_score_shapes",
    "fp8_prefill_topk",
    "fp8_prefill_topk_blocker",
    "fp8_prefill_topk_shapes",
    "indexer_k_norm_rope_insert",
    "indexer_k_norm_rope_insert_blocker",
    "indexer_k_norm_rope_insert_shapes",
    "paged_score_topk_preallocate",
    "paged_score_topk_prefer",
    "paged_score_topk_reset_counts",
    "prefill_topk_workspace_bytes",
    "q_rope_fp8_quant",
    "q_rope_fp8_quant_blocker",
    "q_rope_fp8_quant_shapes",
]
