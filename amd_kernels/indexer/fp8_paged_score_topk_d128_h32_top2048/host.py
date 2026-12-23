# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entry, launch configuration and scratch of the FP8 paged index scorer + top-2048 (one launch)."""

import functools

import torch

from amd_kernels.warm_up import entry

from . import fused as _fused
from . import lists as _lists
from . import merge as _merge
from .geometry import (CHUNK_MAX, CHUNKS_TARGET, pack_target, MAX_ROWS, NCH_MAX, POOL, QMAX, TOPK, chunk_size,
                       list_size, num_chunks, scratch_words, slot_size, COUNTER_GROUPS)

HEADS = 32
DIM = 128
_FORCE = None
_WIDE_BATCH = 4
PAGE = 64
ROW_BYTES = 132
PAGE_BYTES = PAGE * ROW_BYTES


def supports_cache(cache: torch.Tensor) -> bool:
    """The index cache layout: uint8 [pages, 64, 132], page stride >= 8448 bytes and 16-byte aligned."""
    return (
        cache.dtype == torch.uint8
        and cache.ndim == 3
        and tuple(cache.shape[1:]) == (PAGE, ROW_BYTES)
        and cache.stride(2) == 1
        and cache.stride(1) == ROW_BYTES
        and cache.stride(0) >= PAGE_BYTES
        and cache.stride(0) % 16 == 0
    )


_SETS: dict = {}
_ROWS = [MAX_ROWS]


def _index(device) -> int:
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def set_scratch_rows(rows: int) -> None:
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"1 - {MAX_ROWS} scratch rows, got {rows}")
    _ROWS[0] = rows


def scratch_rows() -> int:
    return _ROWS[0]


def release_scratch(device, keep=()) -> None:
    dev = _index(device)
    for key in [k for k in _SETS if k[0] == dev and k[1] not in keep]:
        del _SETS[key]


def _scratch_set(device, stream: int):
    key = (_index(device), stream)
    planes = _SETS.get(key)
    if planes is None:
        words = list(scratch_words(_ROWS[0]))
        words[2] = scratch_words(MAX_ROWS)[2]
        planes = _SETS[key] = tuple(torch.zeros(w, dtype=torch.int32, device=device) for w in words)
    return planes


def _scratch(device: torch.device):
    return _scratch_set(device, torch.cuda.current_stream(device).cuda_stream)


def plan(max_query_len: int, batch: int) -> tuple[int, int, int]:
    if not 1 <= max_query_len <= QMAX:
        raise ValueError(f"1 - {QMAX} query rows a sequence, got {max_query_len}")
    if _FORCE is not None:
        return min(max_query_len, _FORCE[0]), _FORCE[1], (_FORCE[2] if len(_FORCE) > 2 else 512)
    if batch <= 4:
        return min(max_query_len, 2), CHUNKS_TARGET, 512
    min_chunk = 1024 if batch > 16 else 512
    if max_query_len >= 5:
        return 3, 12, min_chunk
    return max_query_len, (20 if batch <= 32 else 10), min_chunk


@functools.cache
def grid_chunks(width: int, target: int, min_chunk: int = 512) -> int:
    return max(num_chunks(n, chunk_size(n, target, min_chunk)) for n in range(64, width + 1, 64))


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _chunk_exe(rows: int):
    return _lists.compile_chunk_lists(rows)


BLOCK_TIERS = (2, 3, 4)
TIER_WIDTHS = (8192, 16384, 131072)


@functools.cache
def merge_blocks(width: int, target: int, min_chunk: int = 512) -> int:
    need = 1
    for n in range(64, width + 1, 64):
        cb = chunk_size(n, target, min_chunk)
        nch = num_chunks(n, cb)
        need = max(need, -(-((nch - 1) * slot_size(list_size(nch, cb)) + cb) // 2048))
    return next(b for b in BLOCK_TIERS if b >= need)


@functools.cache
def _fused_exe(rows: int, blocks: int):
    return _fused.compile_fused(rows, blocks)


@functools.cache
def _merge_exe(blocks: int):
    return _merge.compile_merge(blocks)


def _score_topk(
    q_payload: torch.Tensor,
    weights: torch.Tensor,
    cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_query_len: int,
    out_indices: torch.Tensor,
    out_scores: torch.Tensor,
    uniform: bool = False,
    split: bool = False,
) -> None:
    rows = q_payload.shape[0]
    batch = query_start_loc.numel() - 1
    assert rows <= MAX_ROWS and batch >= 1
    assert q_payload.shape[1:] == (HEADS, DIM) and q_payload.is_contiguous()
    assert q_payload.dtype in (torch.float8_e4m3fn, torch.uint8)
    assert weights.dtype == torch.float32 and weights.shape == (rows, HEADS) and weights.is_contiguous()
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1 and block_table.shape[0] >= batch
    assert query_start_loc.dtype == torch.int32 and row_ends.dtype == torch.int32 and row_ends.shape == (rows,)
    assert out_indices.dtype == torch.int32 and out_indices.shape == (rows, TOPK) and out_indices.stride(1) == 1
    assert out_scores.dtype == torch.float32 and out_scores.shape == (rows, TOPK) and out_scores.stride(1) == 1
    assert supports_cache(cache)
    width = block_table.shape[1] * PAGE
    if width > NCH_MAX * CHUNK_MAX:
        raise ValueError(f"at most {NCH_MAX * CHUNK_MAX} keys a sequence, got a block table of {width}")
    tile, target, min_chunk = plan(max_query_len, batch)
    nch = grid_chunks(width, target, min_chunk)
    keys, pos, meta, full, cnt = _scratch(cache.device)
    assert rows * POOL <= keys.numel(), f"{rows} rows, the stream's scratch holds {keys.numel() // POOL}"
    stream = torch.cuda.current_stream()
    common = (
        q_payload.data_ptr(), 0, cache.data_ptr(), 0, block_table.data_ptr(),
        weights.data_ptr(), row_ends.data_ptr(), query_start_loc.data_ptr(),
    )
    geom = (block_table.stride(0), cache.stride(0), cache.shape[0] - 1, batch)
    tiles = -(-max_query_len // tile)
    assert batch * tiles <= COUNTER_GROUPS
    blocks = merge_blocks(width, target, min_chunk)
    if not split:
        _run_compiled(_fused_exe(tile, blocks), query_start_loc.data_ptr(), block_table.data_ptr(),
                      row_ends.data_ptr(), q_payload.data_ptr(), weights.data_ptr(), 0, cache.data_ptr(),
                      batch, nch, 0, keys.data_ptr(), pos.data_ptr(), meta.data_ptr(), full.data_ptr(),
                      cnt.data_ptr(), out_indices.data_ptr(), out_scores.data_ptr(), block_table.stride(0),
                      cache.stride(0), cache.shape[0] - 1, max_query_len, int(uniform), pack_target(target, min_chunk), out_indices.stride(0),
                      out_scores.stride(0), tiles, tile, batch * nch * tiles,
                      batch * nch * tiles + rows, stream)
        return
    _run_compiled(_chunk_exe(tile), *common, keys.data_ptr(), pos.data_ptr(), meta.data_ptr(),
                  full.data_ptr(), *geom, nch, max_query_len, pack_target(target, min_chunk), int(uniform), batch * nch * tiles, stream)
    _run_compiled(_merge_exe(blocks), query_start_loc.data_ptr(), keys.data_ptr(), pos.data_ptr(),
                  meta.data_ptr(), full.data_ptr(), out_indices.data_ptr(), out_scores.data_ptr(), batch,
                  out_indices.stride(0), out_scores.stride(0), max_query_len, int(uniform), rows, stream)


def prefer_fused(batch: int, width: int) -> bool:
    """Where the fused call beats the unfused scorer + top-k pair (measured; see the package README)."""
    return batch <= 8 and width <= 65536


def _mode(*args, **kwargs):
    return ()


def _sizes(mode):
    wide = tuple(r + 100 * t for t in range(len(BLOCK_TIERS)) for r in range(1, 5))
    narrow = tuple(-(r + 100 * t) for t in range(len(BLOCK_TIERS)) for r in (1, 2))
    return wide + narrow


def _inputs(mode, n, q_payload, weights, cache, block_table, query_start_loc, row_ends, max_query_len,
            out_indices, out_scores, **kwargs):
    device = q_payload.device
    seqs = _WIDE_BATCH + 1 if n > 0 else 1
    rows_a, tier = abs(n) % 100, abs(n) // 100
    n = rows_a
    rows = seqs * n
    width = TIER_WIDTHS[tier]
    z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=device)
    args = (
        z(rows, HEADS, DIM, dtype=q_payload.dtype), z(rows, HEADS, dtype=torch.float32),
        cache, z(seqs, width // PAGE, dtype=torch.int32),
        torch.arange(seqs + 1, dtype=torch.int32, device=device) * n, z(rows, dtype=torch.int32), n,
        z(rows, TOPK, dtype=torch.int32), z(rows, TOPK, dtype=torch.float32),
    )
    return args, {"uniform": kwargs.get("uniform", False)}


fp8_paged_score_topk = entry(
    "indexer/fp8_paged_score_topk_d128_h32_top2048", mode=_mode, sizes=_sizes, inputs=_inputs
)(_score_topk)
