# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Causal prefill attention of bf16 queries over a paged FP8 KV cache on BF16 MFMAs (8 query heads per KV head, head
dim 128, 32-token pages)."""

__all__ = ["fp8kv_prefill", "fp8kv_prefill_reference", "plan_launches", "plan_splits", "warm_up"]


def __getattr__(name):
    if name == "fp8kv_prefill_reference":
        from .reference import fp8kv_prefill_reference

        return fp8kv_prefill_reference
    if name in __all__:
        from . import host

        return getattr(host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
