# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Attention op entries: norm / RoPE / KV insert, a query projection with its RoPE / e4m3 epilogue, MLA and sparse MLA
decode, KDA, SWA decode, SWA draft block, NVFP4 sparse attention, compressor insert, full-attention speculative verify,
paged FP8-KV prefill. Callers import ops from here only (``amd_kernels/README.md``, "Op entries"); each family's
``__all__`` is re-exported."""

from amd_kernels.routes import available

from . import (  # noqa: F401
    bf16_qkv_norm_rope_insert_common,
    compressor_insert_common,
    fp8kv_prefill_common,
    gemma_norm_rope_insert_common,
    kda_common,
    mla_decode_common,
    mxfp8_q_rope_fp8_kv_insert_common,
    norm_rope_insert_common,
    norm_rope_nvfp4_insert_common,
    nvfp4_sparse_attention_common,
    rope_fp8_kv_insert_common,
    sparse_mla_decode_common,
    swa_decode_common,
    swa_draft_block_common,
    verify_decode_common,
)
from .bf16_qkv_norm_rope_insert_common import *  # noqa: F403
from .compressor_insert_common import *  # noqa: F403
from .fp8kv_prefill_common import *  # noqa: F403
from .gemma_norm_rope_insert_common import *  # noqa: F403
from .kda_common import *  # noqa: F403
from .mla_decode_common import *  # noqa: F403
from .mxfp8_q_rope_fp8_kv_insert_common import *  # noqa: F403
from .norm_rope_insert_common import *  # noqa: F403
from .norm_rope_nvfp4_insert_common import *  # noqa: F403
from .nvfp4_sparse_attention_common import *  # noqa: F403
from .rope_fp8_kv_insert_common import *  # noqa: F403
from .sparse_mla_decode_common import *  # noqa: F403
from .swa_decode_common import *  # noqa: F403
from .swa_draft_block_common import *  # noqa: F403
from .verify_decode_common import *  # noqa: F403

__all__ = sorted({
    "available",
    *bf16_qkv_norm_rope_insert_common.__all__,
    *compressor_insert_common.__all__,
    *fp8kv_prefill_common.__all__,
    *gemma_norm_rope_insert_common.__all__,
    *kda_common.__all__,
    *mla_decode_common.__all__,
    *mxfp8_q_rope_fp8_kv_insert_common.__all__,
    *norm_rope_insert_common.__all__,
    *norm_rope_nvfp4_insert_common.__all__,
    *nvfp4_sparse_attention_common.__all__,
    *rope_fp8_kv_insert_common.__all__,
    *sparse_mla_decode_common.__all__,
    *swa_decode_common.__all__,
    *swa_draft_block_common.__all__,
    *verify_decode_common.__all__,
})
