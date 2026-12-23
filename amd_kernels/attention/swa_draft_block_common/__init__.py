# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Draft-block sliding-window attention entries over bf16 K / V pages: the op reads its shape from q and the cache
and routes to the shape package (``_ROUTES`` of ``host.py``); an uncovered call gets a reason from
``swa_draft_block_bf16kv_blocker``."""

from amd_kernels.routes import available

from .host import (
    swa_draft_block_bf16kv,
    swa_draft_block_bf16kv_blocker,
    swa_draft_block_bf16kv_shapes,
    swa_draft_block_bf16kv_warm_up,
)

__all__ = [
    "available",
    "swa_draft_block_bf16kv",
    "swa_draft_block_bf16kv_blocker",
    "swa_draft_block_bf16kv_shapes",
    "swa_draft_block_bf16kv_warm_up",
]
