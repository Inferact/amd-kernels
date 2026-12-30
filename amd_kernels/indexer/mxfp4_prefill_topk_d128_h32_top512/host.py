# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entry point of the prefill indexer's top-512 select: one launch (kernel.py, contract in reference.py)."""

import functools

import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel as _kernel

TOPK = _kernel.K


@functools.cache
def _launcher():
    return _kernel.compile_topk()


def workspace_bytes(rows: int, width: int) -> int:
    """Scratch of one call: none (the candidate list lives in LDS)."""
    return 0


def _mode(*args, **kwargs):
    return ()


def _sizes(mode):
    return (1,)


def _warm_inputs(mode, n, logits, ks, ke, out):
    dev = logits.device
    return (
        (
            torch.zeros(n, 4096, dtype=torch.float32, device=dev),
            torch.zeros(n, dtype=torch.int32, device=dev),
            torch.full((n,), 4096, dtype=torch.int32, device=dev),
            torch.empty(n, TOPK, dtype=torch.int32, device=dev),
        ),
        {},
    )


@entry("indexer.mxfp4_prefill_topk_d128_h32_top512", mode=_mode, sizes=_sizes, inputs=_warm_inputs)
def topk_rows(logits: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, out: torch.Tensor,
              order: torch.Tensor | None = None) -> torch.Tensor:
    """Write the window-relative positions of every row's 512 largest logits of ``[ks, ke)`` into ``out`` (int32
    [rows, 512]), ascending, ties to the smaller position, -1 filling rows of fewer than 512 keys. ``order`` (int32
    [rows], optional) is the order in which the workgroups take the rows, longest window first
    (``argsort(ke - ks, descending=True)``): it only balances a chunk of requests of different lengths and never changes
    the result."""
    rows, width = logits.shape
    assert logits.dtype == torch.float32 and logits.stride(1) == 1 and logits.stride(0) % 4 == 0
    assert logits.data_ptr() % 16 == 0
    assert ks.dtype == ke.dtype == torch.int32 and ks.is_contiguous() and ke.is_contiguous()
    assert ks.shape == ke.shape == (rows,)
    assert out.dtype == torch.int32 and out.shape == (rows, TOPK) and out.stride(1) == 1
    assert order is None or (order.dtype == torch.int32 and order.shape == (rows,) and order.is_contiguous())
    if rows == 0:
        return out
    s = torch.cuda.current_stream()
    _run_compiled(_launcher(), logits.data_ptr(), ks.data_ptr(), ke.data_ptr(), out.data_ptr(), logits.stride(0),
                  out.stride(0), 0 if order is None else order.data_ptr(), rows, s)
    return out
