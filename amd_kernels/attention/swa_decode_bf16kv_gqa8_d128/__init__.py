# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Ergo sliding-window verify attention over bf16 pages, 8 query heads per KV head (FlyDSL, gfx950)."""

MAX_QL = 9  # query rows per request
MAX_WINDOW = 512  # the K slots of a workgroup's chunks fill LDS at this window

__all__ = ["MAX_QL", "MAX_WINDOW", "layer_blocker", "swa_decode_bf16kv"]


def __getattr__(name):
    if name in ("layer_blocker", "swa_decode_bf16kv"):
        from . import host

        return getattr(host, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
