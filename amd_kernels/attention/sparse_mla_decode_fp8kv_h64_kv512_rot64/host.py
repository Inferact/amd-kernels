# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache + launch wrapper of the GLM-5.4 sparse MLA decode attention (64 heads, latent 512 + RoPE 64)."""

import functools

import numpy as np
import torch

from amd_kernels.warm_up import entry

from . import kernel_hg as _kernel_hg

LOG2E = 1.4426950408889634
# Query-row counts a served step reaches (decode / MTP rows 1..64, prefill chunks above)
MAX_ROWS = 1024


def _run_compiled(exe, *args):
    """First call compiles and runs (``flyc.compile``); later calls dispatch the cached CompiledFunction."""
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel_hg(hg: int, p_terms: int, has_extra: bool, splitk: bool = False):
    return _kernel_hg.compile_sparse_mla_decode_hg(hg, p_terms, has_extra, splitk)


@functools.cache
def _get_combine():
    return _kernel_hg.compile_combine()


@functools.cache
def _split_workspace(device: torch.device):
    """Split partials (fp32 [64 rows, 64 heads, 8 splits, 512]) and (m, l) (fp32 [64, 64, 8, 2]) for graph capture."""
    part = torch.empty((64, 64, 8, 512), dtype=torch.float32, device=device)
    ml = torch.empty((64, 64, 8, 2), dtype=torch.float32, device=device)
    return part, ml


@functools.cache
def _on_gfx950() -> bool:
    return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


@functools.cache
def _neg_inf_sink(device: torch.device) -> torch.Tensor:
    return torch.full((_kernel_hg.H,), float("-inf"), dtype=torch.float32, device=device)


def _cache_args(cache: torch.Tensor) -> tuple[int, int]:
    """(log2 block, block stride in rows) of an e4m3 cache [blocks, block, 576] (or [rows, 576])."""
    if cache.dim() == 2:
        return 0, 1
    block = cache.shape[1]
    assert block & (block - 1) == 0, f"block {block}"
    assert cache.stride(1) == _kernel_hg.DK and cache.stride(2) == 1 and cache.stride(0) % _kernel_hg.DK == 0
    return block.bit_length() - 1, cache.stride(0) // _kernel_hg.DK


def supports_sparse_mla_decode(q: torch.Tensor, main_cache: torch.Tensor, num_heads: int | None = None,
                               keys_per_row: int | None = None) -> bool:
    """The kernel's case: gfx950, 64 query heads of 576 dims (latent 512 + RoPE 64), e4m3 q and caches of
    576-byte rows, at most ``_kernel_hg.MAXK`` keys per row (main and extra lists together)."""
    return (
        (keys_per_row is None or keys_per_row <= _kernel_hg.MAXK)
        and _on_gfx950()
        and q.dim() == 3
        and tuple(q.shape[1:]) == (_kernel_hg.H, _kernel_hg.DK)
        and q.dtype in (torch.float8_e4m3fn, torch.uint8)
        and main_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        and main_cache.shape[-1] == _kernel_hg.DK
    )


def plan_hg(rows: int) -> int:
    """Heads per workgroup: 16 up to 20 rows (4 head groups spread a few rows over the CUs), 32 up to 128, 64 above
    (persistent, one workgroup per row; measured on MI355X, rows 1..8192)."""
    return 16 if rows <= 20 else 32 if rows <= 128 else 64


def plan_wgs(units_x: int) -> int:
    """Workgroups per XCD: the fewest that keep the makespan of the units, which then run several in a row."""
    rounds = -(-units_x // 32)
    return -(-units_x // rounds)


def plan_splits(rows: int, nhg: int, splits: int | None = None) -> int:
    """Key-range splits per (row, head group): fill the 256 CUs when the rows' units leave them idle, at most 8."""
    if nhg == 1:
        return 1
    if splits is not None:
        return max(1, min(int(splits), 8)) if rows <= 64 else 1
    return min(8, max(1, 256 // max(1, rows * nhg))) if rows <= 64 else 1


def _sparse_mla_decode(
    q: torch.Tensor,  # [T, 64, 576] e4m3, contiguous
    main_cache: torch.Tensor,  # [blocks, block, 576] e4m3: the sliding window's rows
    main_indptr: torch.Tensor,  # [T + 1] int32
    main_indices: torch.Tensor,  # int32 slot ids
    extra_cache: torch.Tensor | None,  # the top-k rows' cache, or None (no extra list)
    extra_indptr: torch.Tensor | None,
    extra_indices: torch.Tensor | None,
    attn_sink: torch.Tensor | None,  # [>= 64] fp32, or None
    softmax_scale: float,
    q_scale: torch.Tensor,  # [1] fp32
    kv_scale: torch.Tensor,  # [1] fp32
    positions: torch.Tensor | None = None,  # ignored: the output has no inverse-RoPE epilogue
    cos_sin: torch.Tensor | None = None,  # ignored
    out_codes: torch.Tensor | None = None,  # ignored (bf16 output only)
    out_scales: torch.Tensor | None = None,  # ignored
    out_bf16: torch.Tensor | None = None,  # [T, 64, 512] bf16
    *,
    splits: int | None = None,
    p_terms: int = 1,
    hg: int | None = None,
    wgs: int | None = None,
) -> None:  # hg, wgs: heads per workgroup and workgroups per XCD (None: ``plan_hg``, ``plan_wgs``)
    """Attention of every query row over its main list and extra list as one set of keys (``reference.py``), stored as
    bf16 ``out_bf16``. A row with no key gets zeros. At most ``MAX_KEYS`` keys per row (both lists)."""
    rows = q.shape[0]
    if rows == 0:
        return
    assert out_bf16 is not None and out_codes is None and out_scales is None
    assert q.is_contiguous() and q.dtype in (torch.float8_e4m3fn, torch.uint8)
    assert out_bf16.is_contiguous() and out_bf16.dtype == torch.bfloat16
    assert out_bf16.shape == (rows, _kernel_hg.H, _kernel_hg.D)
    out_ptr = out_bf16.data_ptr()
    for t in (main_indptr, main_indices):
        assert t.dtype == torch.int32 and t.is_contiguous()
    has_extra = extra_cache is not None
    m_lg, m_st = _cache_args(main_cache)
    if has_extra:
        x_lg, x_st = _cache_args(extra_cache)
        xc, xip, xid = extra_cache.data_ptr(), extra_indptr.data_ptr(), extra_indices.data_ptr()
    else:
        x_lg = x_st = xc = xip = xid = 0
    sink = _neg_inf_sink(q.device) if attn_sink is None else attn_sink
    assert sink.dtype == torch.float32 and sink.numel() >= _kernel_hg.H
    hg = plan_hg(rows) if hg is None else hg
    nhg = _kernel_hg.H // hg
    S = plan_splits(rows, nhg, splits)
    units_x = -(-rows * nhg * S // 8)
    wgs_x = plan_wgs(units_x) if wgs is None else min(wgs, units_x)
    if S > 1:
        part, ml = _split_workspace(q.device)
        part_ptr, ml_ptr = part.data_ptr(), ml.data_ptr()
    else:
        part_ptr = ml_ptr = 0
    sm = float(np.float32(softmax_scale) * np.float32(LOG2E))
    _run_compiled(
        _get_kernel_hg(hg, p_terms, has_extra, S > 1),
        q.data_ptr(), main_cache.data_ptr(), xc, main_indptr.data_ptr(), main_indices.data_ptr(), xip, xid,
        sink.data_ptr(), out_ptr, part_ptr, ml_ptr, q_scale.data_ptr(), kv_scale.data_ptr(),
        rows, units_x, wgs_x, S, m_lg, m_st, x_lg, x_st, sm, 8 * wgs_x, torch.cuda.current_stream(q.device),
    )  # fmt: skip
    if S > 1:
        _run_compiled(
            _get_combine(),
            part_ptr, ml_ptr, out_ptr, sink.data_ptr(), kv_scale.data_ptr(), rows, S, rows * _kernel_hg.H,
            torch.cuda.current_stream(q.device),
        )  # fmt: skip


def _mode(q, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices, attn_sink,
          softmax_scale, q_scale, kv_scale, positions=None, cos_sin=None, out_codes=None, out_scales=None,
          out_bf16=None, *, splits=None, p_terms=1, hg=None, wgs=None):
    """What a call fixes about its kernels besides the row count (``amd_kernels.warm_up``)."""
    return (extra_cache is not None, p_terms, main_cache.dim(), _cache_args(main_cache),
            None if extra_cache is None else _cache_args(extra_cache), splits)


def _inputs(mode, n, q, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices, attn_sink,
            softmax_scale, q_scale, kv_scale, positions=None, cos_sin=None, out_codes=None, out_scales=None,
            out_bf16=None, *, splits=None, p_terms=1, hg=None, wgs=None):
    """``n`` rows with empty key lists (no row reads a key)."""
    dev = q.device
    zi = torch.zeros(n + 1, dtype=torch.int32, device=dev)
    args = (
        torch.zeros((n,) + tuple(q.shape[1:]), dtype=q.dtype, device=dev), main_cache, zi,
        torch.zeros(1, dtype=torch.int32, device=dev), extra_cache, None if extra_cache is None else zi,
        None if extra_cache is None else torch.zeros(1, dtype=torch.int32, device=dev), attn_sink, softmax_scale,
        q_scale, kv_scale, None, None, None, None,
        torch.zeros((n, 64, 512), dtype=torch.bfloat16, device=dev),
    )  # fmt: skip
    return args, {"splits": splits, "p_terms": p_terms, "hg": hg, "wgs": wgs}


def _sizes(mode):
    return (1, 33, 65, 129)


sparse_mla_decode = entry("attention/sparse_mla_decode_fp8kv_h64_kv512_rot64", mode=_mode, sizes=_sizes,
                          inputs=_inputs)(_sparse_mla_decode)
