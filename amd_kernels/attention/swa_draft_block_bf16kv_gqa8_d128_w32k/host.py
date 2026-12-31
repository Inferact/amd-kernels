# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, split plan and launch of the draft-block bf16 sliding-window attention, 1 or 2 KV heads."""

import functools

import numpy as np
import torch

from . import kernel as _kernel
from . import lds_merge as _merge

MAX_QL = 8
MAX_SPLITS = 32
MAX_REQS = 256


def _run(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _main(ql, splits, window, causal, block_size, kv_heads=1):
    return _kernel.compile_main(ql, splits, window, causal, block_size, kv_heads)


@functools.cache
def _combine(ql, splits, kv_heads=1):
    return _kernel.compile_combine(ql, splits, kv_heads)


# Up to this many requests lds_merge.py is faster (benchmark_draft_block.py, pages 32 and 64); from 12 kernel.py is.
MERGE_MAX_REQS = 8
MERGE_COMBINE = None  # (heads per combine workgroup, slot loads per thread at once), for sweeps


def merge_combine_cfg(num_reqs: int) -> tuple[int, int]:
    if MERGE_COMBINE:
        return MERGE_COMBINE
    return (1, 16) if num_reqs <= 2 else (2, 8)


@functools.cache
def _merge_main(ql, window, causal, block_size, kv_heads=1):
    return _merge.compile_main(ql, window, causal, block_size, kv_heads)


@functools.cache
def _merge_combine(ql, heads, loads, kv_heads=1):
    return _merge.compile_combine(ql, heads, loads, kv_heads)


@functools.cache
def _merge_partials(device: torch.device) -> torch.Tensor:
    return torch.empty(_cu_count(device) * _merge.part_floats(MAX_QL) + 2 * _merge.MAX_REQS, dtype=torch.float32,
                       device=device)


def _swa_draft_merge(q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal, output):
    num_reqs = seq_lens.shape[0]
    G = _cu_count(q.device)
    part = _merge_partials(q.device)
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    _run(_merge_main(ql, window, causal, kv_cache.shape[2]), q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(),
         seq_lens.data_ptr(), part.data_ptr(), part.numel() * 4, num_reqs, G, block_table.stride(0),
         kv_cache.stride(0) * 2, c, stream)
    _run(_merge_combine(ql, *merge_combine_cfg(num_reqs)), seq_lens.data_ptr(), part.data_ptr(),
         part.numel() * 4, output.data_ptr(), num_reqs, G, stream)


@functools.cache
def _partials(device: torch.device) -> torch.Tensor:
    """Split partials, allocated on first use (the warm-up) so that graph capture records no allocation."""
    qt = (MAX_QL + 1) // 2
    return torch.empty(MAX_REQS * MAX_SPLITS * qt * (_kernel.NDT + 1) * 64 * 4, dtype=torch.float32, device=device)


@functools.cache
def _cu_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def plan_splits(num_reqs: int, cus: int = 256) -> int:
    """Workgroups per request: a power of two, at most one round of CUs (one workgroup per CU) and at most 32 (the
    combine's cost grows with the split count). Graph-timed sweep: benchmark_draft_block.py --sweep."""
    per = max(1, cus // max(num_reqs, 1))
    return int(min(MAX_SPLITS, 1 << (per.bit_length() - 1)))


def min_splits(window: int) -> int:
    """A wave looks up the pages of at most 128 chunks (two per lane)."""
    chunks = -(-(window + MAX_QL) // _kernel.CH) + 1
    return -(-chunks // (_kernel.NW * 128))


# Two KV heads: up to this many requests lds_merge.py is as fast or faster (benchmark_draft_block.py --sweep, k 6, 8).
MERGE_MAX_REQS_KV2 = 9
SPLITS_KV2 = (1, 2, 3, 4, 8, 16, 32)


def plan_splits_kv2(num_reqs: int, cus: int = 256) -> int:
    """Two KV heads, workgroups per (request, KV head): the most of ``SPLITS_KV2`` within one round of CUs; past one
    round, the fewest of 1..4 whose last round fills 3/4 of the CUs, else the fullest. Graph-timed sweep:
    benchmark_draft_block.py --kv-heads 2 --sweep."""
    probs = 2 * max(num_reqs, 1)
    if probs <= cus:
        return max(s for s in SPLITS_KV2 if s * probs <= cus)
    fill = {s: ((s * probs - 1) % cus + 1) / cus for s in SPLITS_KV2[:4]}
    return next((s for s in fill if fill[s] >= 0.75), max(fill, key=fill.get))


def swa_draft_block_bf16kv(
    q: torch.Tensor,  # [reqs * ql, 8 * KV heads, 128] bf16
    kv_cache: torch.Tensor,  # [pages, 1 or 2 KV heads, block_size, 256] bf16 (K then V per token), any outer strides
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    seq_lens: torch.Tensor,  # [reqs] int32
    ql: int,
    sm_scale: float,
    window: int,
    causal: bool,
    output: torch.Tensor,  # like q
    splits: int | None = None,
    merge: bool = False,
) -> None:
    """Request r's ``ql`` rows ``r * ql ..`` are the last positions of its sequence; row p sees keys
    ``p - window < k <= p`` (causal; else ``< seq_len``) of its query head's KV head (head // 8). Requests with
    ``seq_len < ql`` write nothing. ``splits`` / ``merge`` force kernel.py with that split count / lds_merge.py."""
    if (hkv := kv_cache.shape[1]) != 1:  # two KV heads: a (request, KV head) is what a request is at one
        num_reqs = seq_lens.shape[0]
        assert q.dtype == torch.bfloat16 and q.is_contiguous() and q.shape[1:] == (16, 128)
        assert kv_cache.dtype == torch.bfloat16 and hkv == 2 and kv_cache.shape[3] == 256
        assert kv_cache.stride(2) == 256 and kv_cache.stride(3) == 1
        assert block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
        assert 1 <= ql <= MAX_QL and num_reqs <= MAX_REQS and output.is_contiguous() and output.shape == q.shape
        if num_reqs == 0:
            return
        G = _cu_count(q.device)
        c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
        stream = torch.cuda.current_stream(q.device)
        page_b, head_b = kv_cache.stride(0) * 2, kv_cache.stride(1) * 2
        if splits is None and num_reqs <= MERGE_MAX_REQS_KV2 or merge:
            assert 2 * num_reqs <= _merge.MAX_REQS
            part = _merge_partials(q.device)
            _run(_merge_main(ql, window, causal, kv_cache.shape[2], 2), q.data_ptr(), kv_cache.data_ptr(),
                 block_table.data_ptr(), seq_lens.data_ptr(), part.data_ptr(), part.numel() * 4, num_reqs, G,
                 block_table.stride(0), page_b, c, stream, head_b)
            _run(_merge_combine(ql, *merge_combine_cfg(2 * num_reqs), 2), seq_lens.data_ptr(), part.data_ptr(),
                 part.numel() * 4, output.data_ptr(), num_reqs, G, stream)
            return
        if splits is None:
            splits = plan_splits_kv2(num_reqs, G)
        assert 2 * num_reqs * splits <= MAX_REQS * MAX_SPLITS  # the partials
        part = _partials(q.device)
        _run(_main(ql, splits, window, causal, kv_cache.shape[2], 2), num_reqs, block_table.stride(0), page_b,
             seq_lens.data_ptr(), block_table.data_ptr(), q.data_ptr(), kv_cache.data_ptr(), output.data_ptr(),
             part.data_ptr(), c, 2 * num_reqs * splits, stream, head_b)
        if splits > 1:
            _run(_combine(ql, splits, 2), num_reqs, seq_lens.data_ptr(), part.data_ptr(), output.data_ptr(),
                 2 * num_reqs * ((ql + 1) // 2) * _kernel.NDT, stream)
        return
    num_reqs = seq_lens.shape[0]
    assert q.dtype == torch.bfloat16 and q.is_contiguous() and q.shape[1:] == (8, 128)
    assert kv_cache.dtype == torch.bfloat16 and kv_cache.shape[3] == 256
    assert kv_cache.stride(2) == 256 and kv_cache.stride(3) == 1
    assert block_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
    assert 1 <= ql <= MAX_QL and num_reqs <= MAX_REQS and output.is_contiguous()
    if num_reqs == 0:
        return
    if splits is None and num_reqs <= MERGE_MAX_REQS or merge:
        _swa_draft_merge(q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal, output)
        return
    if splits is None:
        splits = plan_splits(num_reqs, _cu_count(q.device))
    splits = max(splits, min_splits(window))
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    part = _partials(q.device)
    stream = torch.cuda.current_stream(q.device)
    _run(_main(ql, splits, window, causal, kv_cache.shape[2]), num_reqs, block_table.stride(0),
         kv_cache.stride(0) * 2, seq_lens.data_ptr(), block_table.data_ptr(), q.data_ptr(), kv_cache.data_ptr(),
         output.data_ptr(), part.data_ptr(), c, num_reqs * splits, stream)
    if splits > 1:
        qt = (ql + 1) // 2
        _run(_combine(ql, splits), num_reqs, seq_lens.data_ptr(), part.data_ptr(), output.data_ptr(),
             num_reqs * qt * _kernel.NDT, stream)


def warmup_swa_draft_block_bf16kv(device: torch.device, ql: int, window: int, block_size: int, max_reqs: int,
                             causal: bool = True, kv_heads: int = 1) -> None:
    """Compile and run every split and merge variant up to ``max_reqs`` requests (before graph capture) and allocate
    the partials."""
    cus = _cu_count(device)
    merge_max, plan = (MERGE_MAX_REQS, plan_splits) if kv_heads == 1 else (MERGE_MAX_REQS_KV2, plan_splits_kv2)
    splits = sorted({plan(n, cus) for n in range(1 if kv_heads == 1 else merge_max + 1, max_reqs + 1)})
    q = torch.zeros(ql, 8 * kv_heads, 128, dtype=torch.bfloat16, device=device)
    kv = torch.zeros(2, kv_heads, block_size, 256, dtype=torch.bfloat16, device=device)
    bt = torch.zeros(1, 1, dtype=torch.int32, device=device)
    sl = torch.full((1,), ql, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    for s in splits:
        swa_draft_block_bf16kv(q, kv, bt, sl, ql, 1.0, window, causal, out, splits=s)
    for n in sorted({min(n, max_reqs) for n in (1, merge_max)}):
        qn = torch.zeros(n * ql, 8 * kv_heads, 128, dtype=torch.bfloat16, device=device)
        swa_draft_block_bf16kv(qn, kv, bt.expand(n, 1).contiguous(), sl.expand(n).contiguous(), ql, 1.0, window,
                               causal, torch.empty_like(qn))
    torch.cuda.synchronize(device)
