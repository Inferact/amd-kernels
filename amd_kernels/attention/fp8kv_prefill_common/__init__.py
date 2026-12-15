# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Causal prefill attention entries over a paged e4m3 KV cache (cached prefix plus the new tokens in one launch): the
op reads its shape from q and the cache and routes to the shape package (``_ROUTES`` of ``host.py``); an uncovered call
gets a reason from ``fp8kv_prefill_blocker``."""

from amd_kernels.routes import available

from .host import fp8kv_prefill, fp8kv_prefill_blocker, fp8kv_prefill_shapes, fp8kv_prefill_warm_up

__all__ = ["available", "fp8kv_prefill", "fp8kv_prefill_blocker", "fp8kv_prefill_shapes", "fp8kv_prefill_warm_up"]
