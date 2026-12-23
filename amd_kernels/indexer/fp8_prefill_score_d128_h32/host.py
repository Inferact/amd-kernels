# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entry point of the FP8 prefill scorer: grid sizing and the launch (kernel.py, contract in reference.py)."""

import functools

import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel as _kernel

ROWS_PER_CTA = 4
WAVES = 4
TARGET_CTAS = 2048
MIN_PAGES_PER_SPLIT = 16


@functools.cache
def _launcher():
    return _kernel.compile_score_rows(ROWS_PER_CTA, WAVES)


def grid_for(rows: int, max_pages: int) -> tuple[int, int]:
    """(row groups, key-window splits) of a call over ``rows`` rows whose widest window spans ``max_pages`` pages."""
    groups = -(-rows // ROWS_PER_CTA)
    splits = max(1, min(TARGET_CTAS // groups, max_pages // MIN_PAGES_PER_SPLIT))
    return groups, splits


def _mode(*args, **kwargs):
    return ()


def _sizes(mode):
    return (ROWS_PER_CTA,)


def _warm_inputs(mode, n, q_codes, weights, k_codes, k_scale, ks, ke, out):
    dev = q_codes.device
    return (
        (
            torch.zeros(n, 32, 128, dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(n, 32, dtype=torch.float32, device=dev),
            torch.zeros(64, 128, dtype=torch.float8_e4m3fn, device=dev),
            torch.zeros(64, dtype=torch.float32, device=dev),
            torch.zeros(n, dtype=torch.int32, device=dev),
            torch.full((n,), 64, dtype=torch.int32, device=dev),
            torch.zeros(n, 64, dtype=torch.float32, device=dev),
        ),
        {},
    )


@entry("indexer.fp8_prefill_score_d128_h32", mode=_mode, sizes=_sizes, inputs=_warm_inputs)
def score_rows(
    q_codes: torch.Tensor,
    weights: torch.Tensor,
    k_codes: torch.Tensor,
    k_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write the logits of every row's key window ``[ks, ke)`` into ``out`` ([rows, >= tokens] fp32)."""
    rows, tokens = q_codes.shape[0], k_codes.shape[0]
    assert q_codes.shape[1:] == (32, 128) and q_codes.is_contiguous()
    assert q_codes.dtype in (torch.float8_e4m3fn, torch.uint8)
    assert weights.dtype == torch.float32 and weights.shape == (rows, 32) and weights.is_contiguous()
    assert k_codes.ndim == 2 and k_codes.shape[1] == 128 and k_codes.is_contiguous()
    assert k_codes.dtype in (torch.float8_e4m3fn, torch.uint8)
    assert k_scale.dtype == torch.float32 and k_scale.shape == (tokens,) and k_scale.is_contiguous()
    assert ks.dtype == ke.dtype == torch.int32 and ks.shape == ke.shape == (rows,) and ks.is_contiguous() and ke.is_contiguous()
    assert out.dtype == torch.float32 and out.stride(1) == 1
    assert rows == 0 or out.shape[0] == rows and out.shape[1] >= tokens
    assert out.numel() * 4 <= _kernel.MAX_OUT_BYTES, "logit tile above 2 GiB"
    if rows == 0 or tokens == 0:
        return out
    pages = (tokens + 63) // 64
    groups, splits = grid_for(rows, pages)
    _run_compiled(
        _launcher(),
        q_codes.data_ptr(),
        weights.data_ptr(),
        k_codes.data_ptr(),
        k_scale.data_ptr(),
        ks.data_ptr(),
        ke.data_ptr(),
        out.data_ptr(),
        out.stride(0),
        rows,
        tokens,
        groups,
        splits,
        groups * splits,
        torch.cuda.current_stream(),
    )
    return out
