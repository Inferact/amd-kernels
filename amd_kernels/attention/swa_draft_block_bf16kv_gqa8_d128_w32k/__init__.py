# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Draft-block sliding-window attention over a bf16 KV cache, 8 query heads per KV head (1 or 2 KV heads), head dim
128 (FlyDSL)."""

from . import host
from .host import plan_splits, swa_draft_block_bf16kv, warmup_swa_draft_block_bf16kv
from .reference import check_close, decode_reference

__all__ = ["check_close", "decode_reference", "host", "plan_splits", "swa_draft_block_bf16kv", "warmup_swa_draft_block_bf16kv"]
