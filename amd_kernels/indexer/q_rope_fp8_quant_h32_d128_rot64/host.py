# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch wrapper of the indexer query RoPE + e4m3 quant."""

import functools
import struct

import torch

from amd_kernels.warm_up import entry

from . import kernel as _kernel

HEADS = _kernel.H
DIM = _kernel.D
ROT = _kernel.ROT


def _run_compiled(exe, *args):
    """First call compiles and runs (``flyc.compile``); later calls dispatch the cached CompiledFunction."""
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(cs_bf16: bool, w_bf16: bool, rot_start: int):
    return _kernel.compile_q_rope_fp8_quant(cs_bf16, w_bf16, rot_start)


@functools.cache
def _on_gfx950() -> bool:
    return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def supports_q_rope_fp8_quant(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
    rot_start: int = 0,
) -> bool:
    return (
        _on_gfx950()
        and q.dtype == torch.bfloat16
        and q.dim() == 3
        and tuple(q.shape[1:]) == (HEADS, DIM)
        and q.is_contiguous()
        and positions.dtype == torch.int64
        and positions.dim() == 1
        and positions.shape[0] == q.shape[0]
        and positions.is_contiguous()
        and cos_sin_cache.dtype in (torch.float32, torch.bfloat16)
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == ROT
        and cos_sin_cache.is_contiguous()
        and weights.dtype in (torch.bfloat16, torch.float32)
        and weights.shape == q.shape[:2]
        and weights.is_contiguous()
        and rot_start in (0, 64)
    )


def _q_rope_fp8_quant(
    q: torch.Tensor,  # [n, 32, 128] bf16, contiguous
    positions: torch.Tensor,  # [n] int64
    cos_sin_cache: torch.Tensor,  # [rows, 64] fp32 or bf16
    weights: torch.Tensor,  # [n, 32] bf16 or fp32
    weights_scale: float,
    rot_start: int = 0,
    q_fp8: torch.Tensor | None = None,  # [n, 32, 128] float8_e4m3fn
    weights_out: torch.Tensor | None = None,  # [n, 32] fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE on the 64 dims at ``rot_start`` (0 or 64), per-head ue8m0 e4m3 quant and the scaled head weights."""
    if not supports_q_rope_fp8_quant(q, positions, cos_sin_cache, weights, weights_scale, rot_start):
        raise ValueError("q_rope_fp8_quant: inputs do not fit (see supports_q_rope_fp8_quant)")
    n = q.shape[0]
    dev = q.device
    if q_fp8 is None:
        q_fp8 = torch.empty((n, HEADS, DIM), dtype=torch.float8_e4m3fn, device=dev)
    if weights_out is None:
        weights_out = torch.empty((n, HEADS), dtype=torch.float32, device=dev)
    if n == 0:
        return q_fp8, weights_out
    assert q_fp8.dtype == torch.float8_e4m3fn and tuple(q_fp8.shape) == (n, HEADS, DIM) and q_fp8.is_contiguous()
    assert weights_out.dtype == torch.float32 and tuple(weights_out.shape) == (n, HEADS) and weights_out.is_contiguous()
    _run_compiled(
        _get_kernel(cos_sin_cache.dtype == torch.bfloat16, weights.dtype == torch.bfloat16, rot_start),
        q.data_ptr(),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        weights.data_ptr(),
        q_fp8.data_ptr(),
        weights_out.data_ptr(),
        n,
        cos_sin_cache.shape[0],
        struct.unpack("<i", struct.pack("<f", weights_scale))[0],
        torch.cuda.current_stream(dev),
    )
    return q_fp8, weights_out


def _mode(q, positions, cos_sin_cache, weights, weights_scale, rot_start=0, *args, **kwargs):
    return (cos_sin_cache.dtype == torch.bfloat16, weights.dtype == torch.bfloat16, rot_start)


def _inputs(mode, n, q, positions, cos_sin_cache, weights, weights_scale, rot_start=0, *args, **kwargs):
    dev = q.device
    return (
        torch.zeros((n, *q.shape[1:]), dtype=q.dtype, device=dev),
        torch.zeros(n, dtype=torch.int64, device=dev),
        cos_sin_cache,
        torch.zeros((n, weights.shape[1]), dtype=weights.dtype, device=dev),
        weights_scale,
        rot_start,
    ), {}


q_rope_fp8_quant = entry(
    "indexer/q_rope_fp8_quant_h32_d128_rot64", mode=_mode, sizes=lambda mode: (8,), inputs=_inputs
)(_q_rope_fp8_quant)
