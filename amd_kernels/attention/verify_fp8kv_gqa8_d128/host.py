# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch of the verify attention (partials + combine): by CUs per request and KV heads per GPU, the
one-request kernel (``kernel.py``) with one 4-wave workgroup per CU or four single-wave workgroups per CU, else the
equal-range kernel (``kernel_ranges.py``)."""

import functools

import numpy as np
import torch

from . import MAX_GROUPS, MAX_REQS, max_requests
from . import combine as _combine
from . import combine_ranges as _combine_ranges
from . import kernel as _kernel
from . import kernel_ranges as _kernel_ranges

# Crossovers from isolated calls at one KV head per GPU (sweep: benchmark_verify.py --isolated --tier).
# One 4-wave workgroup per CU while each request has at least this many CUs,
FOUR_WAVE_MIN_CUS = 16
# or at least this many with more than SINGLE_WAVE_MAX_TILES query tiles.
LONG_BLOCK_FOUR_WAVE_MIN_CUS = 32
# Below that, four single-wave workgroups per CU while each request has at least this many CUs.
SINGLE_WAVE_MIN_CUS = 4
# Single-wave workgroups up to this many query tiles; above it the equal-range kernel is faster (empirical).
SINGLE_WAVE_MAX_TILES = 4
# The combine takes 4 heads per workgroup while each request has at most this many CUs.
WIDE_COMBINE_MAX_CUS = 8
# 4-wave at every request count the grid covers from this many KV heads per GPU (sweep: --kv-heads 2 / 4 --tier).
FOUR_WAVE_MIN_KV_HEADS = 2


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(ql, block_size, waves):
    return _kernel.compile_verify(ql, block_size, waves)


@functools.cache
def _get_combine(ql, heads, loads):
    return _combine.compile_combine(ql, heads, loads)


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


def _launch(q, kv_cache, block_table, seq_lens, sm_scale, k_scale, v_scale, output, G, words, main, combine):
    num_reqs = seq_lens.shape[0]
    num_heads, num_kv_heads = q.shape[1], kv_cache.shape[1]
    # One bounded descriptor per z slice. Reserve all slices at warm-up for graph replay.
    assert words * 4 < 1 << 31
    part = _part_buffer(q.device, words * (MAX_GROUPS if num_reqs > MAX_REQS else 1))
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    _run_compiled(
        main,
        q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(), k_scale.data_ptr(),
        part.data_ptr(), words * 4, num_reqs, G, q.stride(0), num_kv_heads, block_table.stride(0),
        kv_cache.stride(0), kv_cache.stride(1), c, stream,
    )
    _run_compiled(
        combine,
        seq_lens.data_ptr(), v_scale.data_ptr(), part.data_ptr(), words * 4, output.data_ptr(), num_reqs, G,
        num_heads, num_kv_heads, stream,
    )


def _verify_ranges(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, G):
    n = seq_lens.shape[0]
    words = (G + MAX_REQS) * _kernel_ranges.part_floats(ql) * kv_cache.shape[1]
    main = _get_kernel_ranges(ql, kv_cache.shape[2], 3 if n <= 16 else 4)
    combine = _get_combine_ranges(ql, 2 if n <= 16 else 8)
    _launch(q, kv_cache, block_table, seq_lens, sm_scale, k_scale, v_scale, output, G, words, main, combine)


@functools.cache
def _grouped_plan(ql, block_size, cus):
    """A group has 32..64 requests. Use single-wave workgroups up to four query tiles."""
    if _kernel.tiles(ql) <= SINGLE_WAVE_MAX_TILES:
        G = cus * _kernel.NW
        return (G, G * _kernel.part_floats(ql) + 2 * MAX_REQS,
                _kernel.compile_verify(ql, block_size, 1, grouped=True),
                _combine.compile_combine(ql, 4, 16, grouped=True))
    return (cus, (cus + MAX_REQS) * _kernel_ranges.part_floats(ql),
            _kernel_ranges.compile_verify(ql, block_size, grouped=True),
            _combine_ranges.compile_combine(ql, 8, grouped=True))


def verify_fp8kv(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, grid=None):
    """Request r's rows r ql .. r ql + ql are the last positions of its sequence; row p sees keys k <= p. q: heads
    packed, rows 16-byte aligned and not overlapping (e.g. a view into a fused qkv output)."""
    rows, num_heads, head_dim = q.shape
    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return
    assert num_reqs <= max_requests(kv_cache.shape[1], ql) and rows == num_reqs * ql
    assert q.stride(2) == 1 and q.stride(1) == head_dim and q.stride(0) >= num_heads * head_dim
    assert q.stride(0) % 8 == 0 and q.data_ptr() % 16 == 0 and rows * q.stride(0) < 1 << 31
    assert output.is_contiguous()
    num_kv_heads, block_size = kv_cache.shape[1], kv_cache.shape[2]
    assert kv_cache.shape[3] == 2 * _kernel.D and kv_cache.stride(2) == 2 * _kernel.D and kv_cache.stride(3) == 1
    cus = _cu_count(q.device)
    if num_reqs > MAX_REQS:
        assert num_heads == _kernel.HG and num_kv_heads == 1 and head_dim == _kernel.D
        assert seq_lens.ndim == 1 and seq_lens.stride(0) == 1
        assert block_table.ndim == 2 and block_table.shape[0] >= num_reqs
        assert block_table.shape[1] > 0 and block_table.stride(1) == 1
        plan = _grouped_plan(ql, block_size, cus)
        _launch(q, kv_cache, block_table, seq_lens, sm_scale, k_scale, v_scale, output, *plan)
        return
    long_block = _kernel.tiles(ql) > SINGLE_WAVE_MAX_TILES
    if num_kv_heads >= FOUR_WAVE_MIN_KV_HEADS:
        min_cus = 1  # one workgroup per CU: the grid still has to cover the requests
    else:
        min_cus = LONG_BLOCK_FOUR_WAVE_MIN_CUS if long_block else FOUR_WAVE_MIN_CUS
    if num_reqs * min_cus <= cus:
        waves = _kernel.NW
    elif not long_block and num_reqs * SINGLE_WAVE_MIN_CUS <= cus:
        waves = 1
    else:
        G = grid or grid_size(num_reqs, cus)
        _verify_ranges(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale, output, G)
        return
    G = grid or grid_size(num_reqs, cus) * (_kernel.NW // waves)
    heads = 4 if num_reqs * WIDE_COMBINE_MAX_CUS >= cus else 1
    assert G >= num_reqs
    words = G * _kernel.part_floats(ql) * num_kv_heads + 2 * MAX_REQS
    main = _get_kernel(ql, block_size, waves)
    combine = _get_combine(ql, heads, 32 if num_reqs == 1 else 16)
    _launch(q, kv_cache, block_table, seq_lens, sm_scale, k_scale, v_scale, output, G, words, main, combine)
