# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch wrapper of the indexer key norm/RoPE/e4m3 page-cache insert."""

import functools
import struct

import torch

from amd_kernels.warm_up import entry

from . import kernel as _kernel

DIM = _kernel.D
ROT = _kernel.ROT
PAGE = _kernel.PAGE
PAGE_BYTES = _kernel.PAGE_BYTES


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(cs_bf16: bool, rot_start: int):
    return _kernel.compile_indexer_k_norm_rope_fp8_insert(cs_bf16, rot_start)


@functools.cache
def _on_gfx950() -> bool:
    return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def supports_indexer_k_norm_rope_insert(
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    rot_start: int = 0,
) -> bool:
    return (
        _on_gfx950()
        and k.dtype == torch.bfloat16
        and k.dim() == 2
        and k.shape[1] == DIM
        and k.is_contiguous()
        and positions.dtype == torch.int64
        and positions.shape == (k.shape[0],)
        and positions.is_contiguous()
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == ROT
        and cos_sin_cache.is_contiguous()
        and norm_weight.dtype == torch.float32
        and norm_bias.dtype == torch.float32
        and norm_weight.shape == norm_bias.shape == (DIM,)
        and norm_weight.is_contiguous()
        and norm_bias.is_contiguous()
        and slot_mapping.dtype == torch.int64
        and slot_mapping.shape == (k.shape[0],)
        and slot_mapping.is_contiguous()
        and cache.dtype == torch.uint8
        and cache.dim() == 3
        and tuple(cache.shape[1:]) == (PAGE, 132)
        and cache.stride(2) == 1
        and cache.stride(1) == 132
        and cache.stride(0) >= PAGE_BYTES
        and cache.stride(0) % 4 == 0
        and rot_start in (0, 64)
    )


def _indexer_k_norm_rope_insert(
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    slot_mapping: torch.Tensor,
    cache: torch.Tensor,
    rot_start: int = 0,
) -> torch.Tensor:
    """Writes the normed, RoPE'd, e4m3-quantized index keys into ``cache`` in place; returns ``cache``."""
    if not supports_indexer_k_norm_rope_insert(
        k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start
    ):
        raise ValueError("indexer_k_norm_rope_insert: inputs do not fit (see supports_indexer_k_norm_rope_insert)")
    n = k.shape[0]
    if n:
        dev = k.device
        _run_compiled(
            _get_kernel(cos_sin_cache.dtype == torch.bfloat16, rot_start),
            k.data_ptr(),
            positions.data_ptr(),
            cos_sin_cache.data_ptr(),
            norm_weight.data_ptr(),
            norm_bias.data_ptr(),
            struct.unpack("<i", struct.pack("<f", eps))[0],
            slot_mapping.data_ptr(),
            cache.data_ptr(),
            n,
            cos_sin_cache.shape[0],
            int(cache.stride(0)),
            torch.cuda.current_stream(dev),
        )
    return cache


def _mode(k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start=0, *a, **kw):
    return (cos_sin_cache.dtype == torch.bfloat16, rot_start)


def _inputs(mode, n, k, positions, cos_sin_cache, norm_weight, norm_bias, eps, slot_mapping, cache, rot_start=0, *a, **kw):
    dev = k.device
    return (
        torch.zeros((n, DIM), dtype=k.dtype, device=dev),
        torch.zeros(n, dtype=torch.int64, device=dev),
        cos_sin_cache,
        norm_weight,
        norm_bias,
        eps,
        torch.zeros(n, dtype=torch.int64, device=dev),
        cache,
        rot_start,
    ), {}


indexer_k_norm_rope_insert = entry(
    "indexer/indexer_k_norm_rope_fp8_insert_d128_rot64_p64", mode=_mode, sizes=lambda mode: (8,), inputs=_inputs
)(_indexer_k_norm_rope_insert)
