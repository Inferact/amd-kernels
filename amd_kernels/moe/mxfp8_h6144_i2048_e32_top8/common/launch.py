# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project

# Portions adapted from ROCm/aiter (https://github.com/ROCm/aiter),
# aiter/ops/flydsl/kernels/tensor_shim.py at b2bca5da1e:
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP4 FlyDSL MoE launch helpers.

``_run_compiled`` follows the compile-and-cache launch shim from ROCm/aiter
(https://github.com/ROCm/aiter, ``aiter/ops/flydsl/kernels/tensor_shim.py``).
"""

import functools

import flydsl.compiler as flyc
import torch

from .reduce_bf16 import (
    compile_moe_reduce_bf16,
)
from .sort import compile_moe_sort
from .tile_map import compile_tile_map


def _u8_flat(t: torch.Tensor) -> torch.Tensor:
    """The flat byte view the kernels take their tensors as."""
    return t.view(torch.uint8).view(-1)


def _run_compiled(exe, *args):
    """First call compiles and runs (``flyc.compile``); later calls dispatch the
    cached CompiledFunction (the shim aiter ships in ``ops/flydsl/kernels``)."""
    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


_launches: dict[str, object] = {}


def _get(compile_fn, **kw):
    """One launch object per distinct kernel. The kernels depend on ``n_tokens``
    only through a few buckets, so launches built for different ``n_tokens`` are
    shared by kernel name (the compiled code hangs off the launch object)."""
    launch = compile_fn(**kw)
    return _launches.setdefault(launch.kernel_name, launch)


@functools.cache
def _get_sort(num_experts: int, topk: int, block_m: int, skip_invalid: bool = False,
              map_ids: bool = False):
    return compile_moe_sort(E=num_experts, topk=topk, block_m=block_m, skip_invalid=skip_invalid,
                            map_ids=map_ids)


@functools.cache
def _get_tile_map(intermediate_size: int, block_m: int, a_group_bj: int = 0):
    return compile_tile_map(I=intermediate_size, BM=block_m, a_group_bj=a_group_bj)


@functools.cache
def _get_reduce_bf16(hidden_size: int, topk: int):
    return compile_moe_reduce_bf16(H=hidden_size, topk=topk)
