# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch of the verify attention (partials + combine): up to ``ONE_REQ_MAX_REQS`` requests the
one-request-per-workgroup kernel (``kernel.py``), above that the equal-range kernel (``kernel_ranges.py``)."""

import functools

import numpy as np
import torch

from . import MAX_REQS
from . import combine as _combine
from . import combine_ranges as _combine_ranges
from . import kernel as _kernel
from . import kernel_ranges as _kernel_ranges

# The one-request kernel is faster up to 3 requests at every context mix and page size measured; from 4 it is not
# (benchmark_verify.py --page 32 / 64 / 128).
ONE_REQ_MAX_REQS = 3


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(ql, block_size):
    return _kernel.compile_verify(ql, block_size)


@functools.cache
def _get_combine(ql):
    return _combine.compile_combine(ql, 1, 16)


@functools.cache
def _cu_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _part_buffer(device, numel):
    return torch.empty(numel, dtype=torch.float32, device=device)


def grid_size(num_reqs, cus):
    return cus


@functools.cache
def _get_kernel_ranges(ql, block_size, stages):
    return _kernel_ranges.compile_verify(ql, block_size, stages, True)


@functools.cache
def _get_combine_ranges(ql, dg):
    return _combine_ranges.compile_combine(ql, dg)


def _verify_ranges(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, G):
    num_reqs = seq_lens.shape[0]
    num_heads, num_kv_heads = q.shape[1], kv_cache.shape[1]
    part = _part_buffer(q.device, (G + MAX_REQS) * _kernel_ranges.part_floats(ql) * num_kv_heads)
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    _run_compiled(
        _get_kernel_ranges(ql, kv_cache.shape[2], 3 if num_reqs <= 16 else 4),  # 2-5% faster, same bits, up to 16 requests
        q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), k_scale.data_ptr(),
        part.data_ptr(), part.numel() * 4, num_reqs, G, q.stride(0), num_kv_heads, block_table.stride(0),
        kv_cache.stride(0), kv_cache.stride(1), c, stream,
    )
    _run_compiled(
        _get_combine_ranges(ql, 2 if num_reqs <= 16 else 8),
        seq_lens.data_ptr(), v_scale.data_ptr(), part.data_ptr(), part.numel() * 4, output.data_ptr(), num_reqs, G,
        num_heads, num_kv_heads, stream,
    )


def verify_fp8kv(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, grid=None):
    """Request r's rows r ql .. r ql + ql are the last positions of its sequence; row p sees keys k <= p. q: heads
    packed, rows 16-byte aligned and not overlapping (e.g. a view into a fused qkv output)."""
    rows, num_heads, head_dim = q.shape
    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return
    assert num_reqs <= MAX_REQS and rows == num_reqs * ql
    assert q.stride(2) == 1 and q.stride(1) == head_dim and q.stride(0) >= num_heads * head_dim
    assert q.stride(0) % 8 == 0 and q.data_ptr() % 16 == 0 and rows * q.stride(0) < 1 << 31
    assert output.is_contiguous()
    num_kv_heads, block_size = kv_cache.shape[1], kv_cache.shape[2]
    assert kv_cache.shape[3] == 2 * _kernel.D and kv_cache.stride(2) == 2 * _kernel.D and kv_cache.stride(3) == 1
    G = grid or grid_size(num_reqs, _cu_count(q.device))
    if num_reqs > ONE_REQ_MAX_REQS:
        _verify_ranges(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, G)
        return
    assert G >= num_reqs
    pf = _kernel.part_floats(ql)
    part = _part_buffer(q.device, G * pf * num_kv_heads + 2 * MAX_REQS)
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    _run_compiled(
        _get_kernel(ql, block_size),
        q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), k_scale.data_ptr(),
        part.data_ptr(), part.numel() * 4, num_reqs, G, q.stride(0), num_kv_heads, block_table.stride(0),
        kv_cache.stride(0), kv_cache.stride(1), c, stream,
    )
    _run_compiled(
        _get_combine(ql),
        seq_lens.data_ptr(), v_scale.data_ptr(), part.data_ptr(), part.numel() * 4, output.data_ptr(), num_reqs, G,
        num_heads, num_kv_heads, stream,
    )
