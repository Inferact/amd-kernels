# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Speculative-verify attention entries of full-attention layers over e4m3 K / V pages: the op reads its shape from q
and the cache and routes to the shape package (``_ROUTES`` of ``verify.py``); an uncovered call gets a reason from
``verify_fp8kv_blocker``."""

from amd_kernels.routes import available

from .verify import verify_fp8kv, verify_fp8kv_blocker, verify_fp8kv_shapes

__all__ = ["available", "verify_fp8kv", "verify_fp8kv_blocker", "verify_fp8kv_shapes"]
