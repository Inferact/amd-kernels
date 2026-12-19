# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Speculative-verify attention of full-attention layers over fp8 pages, 8 query heads per KV head (FlyDSL, gfx950)."""

CH = 32  # keys per chunk
MAX_QL = 10  # query positions per request
MAX_REQS = 64  # requests per work map (one per wave lane)
MAX_GROUPS = 4
__all__ = ["verify_fp8kv"]


def max_requests(num_kv_heads: int, query_len: int) -> int:
    return MAX_GROUPS * MAX_REQS if num_kv_heads == 1 and query_len in (5, 7, 9) else MAX_REQS


def __getattr__(name):
    if name in __all__:
        from . import host

        return getattr(host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
