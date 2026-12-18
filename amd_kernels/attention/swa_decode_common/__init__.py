# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sliding-window decode attention entries over e4m3 K / V pages (``decode.py``) and bf16 K / V pages
(``decode_bf16kv.py``): the op reads its shape from q and the cache and
routes to the shape package (``_ROUTES`` of ``decode.py``); an uncovered call gets a reason from ``*_blocker``."""

from amd_kernels.routes import available

from .decode_bf16kv import (
    swa_decode_bf16kv,
    swa_decode_bf16kv_blocker,
    swa_decode_bf16kv_layer_blocker,
    swa_decode_bf16kv_shapes,
)
from .decode import (
    swa_decode_layer_blocker,
    swa_decode_max_query_len,
    swa_decode_oproj_input,
    swa_decode_oproj_input_blocker,
    swa_decode_oproj_input_shapes,
)

__all__ = [
    "available",
    "swa_decode_bf16kv",
    "swa_decode_bf16kv_blocker",
    "swa_decode_bf16kv_layer_blocker",
    "swa_decode_bf16kv_shapes",
    "swa_decode_layer_blocker",
    "swa_decode_max_query_len",
    "swa_decode_oproj_input",
    "swa_decode_oproj_input_blocker",
    "swa_decode_oproj_input_shapes",
]
