# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Launch of the query projection + RoPE / e4m3 epilogue + KV insert; the entry."""

import functools
from typing import NamedTuple

import torch

from amd_kernels.warm_up import entry

from . import kernel as _kernel

H, D, ROT, N, K = _kernel.H, _kernel.D, _kernel.ROT, _kernel.N, _kernel.K
SCALE_COLS = K // 32


# 256-row M parents at which row-major tiles beat the XCD remap (8192 rows: 331 vs 388 us): benchmark_chain.py
ROW_MAJOR_PARENTS = frozenset((32, 64))
# rows a launch takes: the e4m3 q [rows, 64, 512] and every byte offset stay below 2^31
MAX_ROWS = 32768
assert MAX_ROWS * N < 2**31


@functools.cache
def _gemm_exe(tiles: tuple, top: bool, block_size: int, one_round: bool, xcd_remap: bool):
    return _kernel.compile_q_rope_gemm(tiles=tiles, top=top, block_size=block_size, one_round=one_round,
                                       xcd_remap=xcd_remap)  # fmt: skip


class Launch(NamedTuple):
    """The GEMM launch: work items [0, n_work) of the 256x256 parent grid in ``tiles`` sub-tiles (``top``: a
    parent's first 128 rows only)."""

    tiles: tuple
    top: bool
    n_work: int


def _launch(m: int, tiles: tuple, top: bool = False) -> Launch:
    parents = (m + 255) // 256 * (N // 256)
    items = (256 // (64 * tiles[1])) * (1 if top else 256 // (64 * tiles[0]))
    return Launch(tiles, top, parents if items == 1 else (parents + 7) // 8 * 8 * items)


def plan(m: int) -> Launch:
    """The launch for m rows: up to 128 rows the 128x128 sub-tiles of the parents' top halves, 129-256 rows 128x256
    sub-tiles, 257-512 rows 256x256 tiles (each one round of the 256 CUs), 513-768 rows 128x256 sub-tiles in three
    rounds, then 256x256 tiles. One launch at every row count: a second launch for a remainder round costs its own
    pipeline fill and tail (measured with ``benchmark_chain.py``)."""
    if m <= 128:
        return _launch(m, (2, 2), top=True)
    if m <= 256 or 512 < m <= 768:
        return _launch(m, (2, 4))
    return _launch(m, (4, 4))


@functools.cache
def _on_gfx950() -> bool:
    return torch.cuda.is_available() and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def supports_mxfp8_q_rope_fp8_kv_insert(codes, scale, weight, weight_scale, kv_cache, cos_sin_cache, kv=None,
                                        q_fp8=None, slot_mapping=None, positions=None) -> bool:  # fmt: skip
    """Whether the kernel takes these tensors (the ones given): dtypes, shapes, rows and device; it reads them as raw
    bytes."""
    m = codes.shape[0] if codes.dim() == 2 else -1
    rows_of = lambda t, dims, dtypes: t is None or (  # noqa: E731
        t.dtype in dtypes and t.dim() == 1 + len(dims) and t.shape[0] >= m and tuple(t.shape[1:]) == dims
        and t.is_contiguous() and t.device == codes.device)  # fmt: skip
    return (
        _on_gfx950()
        and codes.is_cuda
        and codes.dtype == torch.float8_e4m3fn
        and codes.dim() == 2
        and codes.shape[1] == K
        and m <= MAX_ROWS
        and scale.dtype == torch.uint8
        and weight.dtype in (torch.float8_e4m3fn, torch.uint8)
        and tuple(weight.shape) == (N, K)
        and weight_scale.dtype == torch.uint8
        and tuple(weight_scale.shape) == (N, SCALE_COLS)
        and kv_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        and kv_cache.dim() == 3
        and kv_cache.shape[2] == D
        and cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.shape[1] == ROT
        and all(t.device == codes.device for t in (scale, weight, weight_scale, kv_cache, cos_sin_cache))
        and rows_of(kv, (D,), (torch.bfloat16,))
        and rows_of(q_fp8, (H, D), (torch.float8_e4m3fn, torch.uint8))
        and rows_of(slot_mapping, (), (torch.int64,))
        and rows_of(positions, (), (torch.int64,))
        and (kv is None or kv.shape[0] == m)
        and (q_fp8 is None or q_fp8.shape[0] == m)
    )


def _mxfp8_q_rope_fp8_kv_insert(
    codes: torch.Tensor,  # [n, 1280] e4m3, row-major
    scale: torch.Tensor,  # [ceil(n / 32) * 32, 40] E8M0 in AITER's shuffled layout
    weight: torch.Tensor,  # [32768, 1280] e4m3 in AITER's (16, 16) layout
    weight_scale: torch.Tensor,  # [32768, 40] E8M0, shuffled (``preshuffle_weight_scale``)
    kv: torch.Tensor,  # [n, 512] bf16
    q_fp8: torch.Tensor,  # [n, 64, 512] e4m3, written
    kv_cache: torch.Tensor,  # [pages, block_size, 512] e4m3
    slot_mapping: torch.Tensor,  # [>= n] int64, < 0 skips
    positions: torch.Tensor,  # [n] int64
    cos_sin_cache: torch.Tensor,  # [rows, 64] fp32
    kv_scale: torch.Tensor,  # fp32 scalar
    q_scale_inv: torch.Tensor,  # fp32 scalar
    n_insert: int | None = None,
) -> None:
    from amd_kernels.common.tensor_shim import _run_compiled

    n = codes.shape[0]
    if n == 0:
        return
    assert codes.is_contiguous() and kv.is_contiguous() and q_fp8.is_contiguous()
    assert scale.is_contiguous() and scale.shape[0] >= (n + 31) // 32 * 32 and scale.shape[1] == SCALE_COLS
    assert tuple(kv.shape) == (n, D) and tuple(q_fp8.shape) == (n, H, D)
    assert positions.dtype == torch.int64 and positions.is_contiguous() and positions.shape[0] >= n
    assert n <= MAX_ROWS, n
    assert slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous() and slot_mapping.shape[0] >= n
    assert cos_sin_cache.is_contiguous() and kv_scale.dtype == q_scale_inv.dtype == torch.float32
    assert kv_cache.stride(2) == 1 and kv_cache.stride(1) == D
    ln = plan(n)
    one_round = ln.n_work <= _kernel.GRID_MAX
    # one round: a workgroup per work item, a KV row per wave, no side buffer
    assert not one_round or n <= _kernel._N_WAVES * ln.n_work, (n, ln)
    side = torch.empty(1 if one_round else n * H * ROT, dtype=torch.bfloat16, device=codes.device)
    xcd_remap = one_round or (n + 255) // 256 not in ROW_MAJOR_PARENTS
    i8 = lambda t: t.view(torch.int8).reshape(-1)  # noqa: E731
    u8 = lambda t: t.view(torch.uint8).reshape(-1)  # noqa: E731
    _run_compiled(
        _gemm_exe(ln.tiles, ln.top, kv_cache.shape[1], one_round, xcd_remap), i8(codes), i8(weight), i8(q_fp8), side,
        u8(scale), u8(weight_scale), q_scale_inv.view(-1), n, 0, ln.n_work, kv.data_ptr(), positions.data_ptr(),
        cos_sin_cache.data_ptr(), slot_mapping.data_ptr(), kv_cache.data_ptr(), kv_scale.data_ptr(),
        cos_sin_cache.shape[0], n, n if n_insert is None else n_insert, kv_cache.stride(0) * kv_cache.element_size(),
        torch.cuda.current_stream(codes.device),
    )  # fmt: skip


def _mode(codes, scale, weight, weight_scale, kv, q_fp8, kv_cache, *args, **kwargs):
    """What a call fixes about its kernel (``amd_kernels.warm_up``): the cache page size; the row count picks the
    tile."""
    return (kv_cache.shape[1],)


# one row count per launch plan (``plan``) and tile order (``ROW_MAJOR_PARENTS``)
_SIZES = (128, 256, 512, 768, 1024, 8192)


def _inputs(mode, n, codes, scale, weight, weight_scale, kv, q_fp8, kv_cache, slot_mapping, positions, cos_sin_cache,
            kv_scale, q_scale_inv, n_insert=None):  # fmt: skip
    """``n`` rows of zero codes with slot -1 (writes no cache byte)."""
    dev = codes.device
    return (
        torch.zeros((n, K), dtype=codes.dtype, device=dev),
        torch.full(((n + 31) // 32 * 32, SCALE_COLS), 127, dtype=torch.uint8, device=dev),
        weight,
        weight_scale,
        torch.zeros((n, D), dtype=kv.dtype, device=dev),
        torch.empty((n, H, D), dtype=torch.float8_e4m3fn, device=dev),
        kv_cache,
        torch.full((n,), -1, dtype=torch.int64, device=dev),
        torch.zeros(n, dtype=torch.int64, device=dev),
        cos_sin_cache,
        kv_scale,
        q_scale_inv,
    ), {}


mxfp8_q_rope_fp8_kv_insert = entry(
    "attention/mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280", mode=_mode, sizes=lambda mode: _SIZES, inputs=_inputs
)(_mxfp8_q_rope_fp8_kv_insert)
mxfp8_q_rope_fp8_kv_insert.__doc__ = """``q_fp8`` = e4m3(RoPE(bf16(codes @ W^T)) * q_scale_inv) and the first ``n_insert``
KV rows (None: all) with a slot into the cache as e4m3(RoPE(kv) / kv_scale) (``reference.py``), in one launch.
CUDA-graph safe (static launch arguments, no host sync); deterministic."""


def preshuffle_weight_scale(weight_scale: torch.Tensor) -> torch.Tensor:
    """The served linear's E8M0 weight scales, [32768, 40] or the checkpoint's 32 x 32 blocks [1024, 40], -> the
    layout the GEMM reads (rows expanded, AITER's shuffle); its weight is AITER's (16, 16) layout as it is."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    assert weight_scale.dtype == torch.uint8
    if tuple(weight_scale.shape) == (N // 32, SCALE_COLS):
        weight_scale = weight_scale.repeat_interleave(32, dim=0)
    assert tuple(weight_scale.shape) == (N, SCALE_COLS)
    return shuffle_scale_a16w4(weight_scale.contiguous(), 1, False)
