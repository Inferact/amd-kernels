# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""K norm + RoPE and the K / V inserts of the context rows' fused K / V projection into every layer's bf16 cache
(``kernel.py``)."""

import functools
import struct

import torch

from amd_kernels.warm_up import entry

from . import kernel as _kernel

D = _kernel.D


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(nl: int, nkv: int, block_size: int):
    return _kernel.compile_kv_norm_rope_insert(nkv, nl, block_size)


_CAPTURE_BLOCKER = "first call with these caches inside CUDA graph capture (their pointer table is built eagerly)"
_tables: dict[tuple, torch.Tensor] = {}


def _table_key(kv_caches, device) -> tuple:
    return tuple(c.data_ptr() for c in kv_caches), device


def _pointer_table(key) -> torch.Tensor:
    table = _tables.get(key)
    if table is None:
        if torch.cuda.is_current_stream_capturing():  # a host -> device copy cannot be captured
            raise RuntimeError(f"kv_norm_rope_insert_multilayer: {_CAPTURE_BLOCKER}")
        table = _tables[key] = torch.tensor(key[0], dtype=torch.int64, device=key[1])
    return table


def capture_blocker(kv: torch.Tensor, kv_caches: list[torch.Tensor], k_scales=None, v_scales=None) -> str | None:
    """Why this call cannot run in the CUDA graph being captured (None: it can)."""
    if not (torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing()):
        return None
    if _table_key(kv_caches, kv.device) in _tables:
        return None
    return _CAPTURE_BLOCKER


def supports_multilayer(kv_caches: list[torch.Tensor], k_scales=None, v_scales=None) -> bool:
    """Whether ``kv_norm_rope_insert_multilayer`` takes these caches: bf16 ``[pages, kv_heads, page, 256]``, unit last
    stride, 16-byte aligned token and head strides, every layer the same shape and strides."""
    if not kv_caches or any(c.numel() == 0 for c in kv_caches):
        return False
    c0 = kv_caches[0]
    if c0.dtype != torch.bfloat16 or c0.dim() != 4 or c0.shape[3] != 2 * D or c0.stride(3) != 1:
        return False
    if c0.stride(2) % 8 or c0.stride(1) % 8 or c0.stride(0) % 8 or any(c.data_ptr() % 16 for c in kv_caches):
        return False
    ref = (c0.dtype, tuple(c0.shape[1:]), c0.stride())
    return all((c.dtype, tuple(c.shape[1:]), c.stride()) == ref for c in kv_caches)


def _kv_norm_rope_insert_multilayer(
    kv: torch.Tensor,  # [n, nl * 2 * nkv * 128] bf16, per layer K heads then V heads; unit column stride
    positions: torch.Tensor,  # [n] int64
    k_norm_weight: torch.Tensor,  # [nl, 128] bf16
    cos_sin_cache: torch.Tensor,  # [rows, 128] bf16 (cos | sin)
    kv_caches: list[torch.Tensor],  # nl x [pages, nkv, page, 256] bf16
    slot_mappings: list[torch.Tensor],  # nl x [>= n_insert] int64 (< 0 skips)
    k_scales=None,
    v_scales=None,
    eps: float = 1e-6,
    n_insert: int | None = None,
) -> None:
    """K norm + RoPE and the K / V inserts of the context rows into every layer's cache; only the first
    ``n_insert`` rows (None: all), and none past the shortest slot mapping, have slots."""
    n = kv.shape[0]
    nl = len(kv_caches)
    if n == 0 or nl == 0:
        return
    nkv = kv_caches[0].shape[1]
    block_size = kv_caches[0].shape[2]
    assert supports_multilayer(kv_caches)
    assert kv.dtype == torch.bfloat16 and kv.stride(1) == 1 and kv.stride(0) % 8 == 0
    assert kv.shape[1] == nl * 2 * nkv * D
    assert positions.dtype == torch.int64 and positions.is_contiguous()
    assert k_norm_weight.shape == (nl, D) and k_norm_weight.is_contiguous()
    assert k_norm_weight.dtype == torch.bfloat16
    assert cos_sin_cache.dtype == torch.bfloat16 and cos_sin_cache.is_contiguous()
    assert cos_sin_cache.shape[1] == _kernel.ROT
    n_insert = min(n if n_insert is None else n_insert, n, *(s.shape[0] for s in slot_mappings))
    table = _pointer_table(_table_key(kv_caches, kv.device))
    slots = slot_mappings[0]
    slot_stride = 0
    if any(s.data_ptr() != slots.data_ptr() for s in slot_mappings):
        slots = torch.stack([s[:n_insert] for s in slot_mappings])
        slot_stride = slots.stride(0)
    assert slots.dtype == torch.int64 and slots.stride(-1) == 1
    es = kv_caches[0].element_size()
    _run_compiled(
        _get_kernel(nl, nkv, block_size),
        kv.data_ptr(),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        k_norm_weight.data_ptr(),
        table.data_ptr(),
        slots.data_ptr(),
        n,
        kv.stride(0),
        slot_stride,
        n_insert,
        struct.unpack("<I", struct.pack("<f", eps))[0],
        cos_sin_cache.shape[0],
        kv_caches[0].stride(0) * es,
        kv_caches[0].stride(1) * es,
        kv_caches[0].stride(2) * es,
        torch.cuda.current_stream(kv.device),
    )


def _ml_mode(kv, positions, k_norm_weight, cos_sin_cache, kv_caches, slot_mappings, k_scales=None, v_scales=None,
             eps=1e-6, n_insert=None):
    """What a call fixes about its kernel (``amd_kernels.warm_up``; the row count does not)."""
    return len(kv_caches), kv_caches[0].shape[1], kv_caches[0].shape[2]


def _ml_inputs(mode, n, kv, positions, k_norm_weight, cos_sin_cache, kv_caches, slot_mappings, k_scales=None,
               v_scales=None, eps=1e-6, n_insert=None):
    """``n`` rows of zeros with slot -1 (writes nothing; the caller's caches)."""
    nl, nkv, _ = mode
    dev = positions.device
    x = torch.zeros((n, nl * 2 * nkv * D), dtype=torch.bfloat16, device=dev)
    pos = torch.zeros(n, dtype=torch.int64, device=dev)
    slots = torch.full((n,), -1, dtype=torch.int64, device=dev)
    return (x, pos, k_norm_weight, cos_sin_cache, kv_caches, [slots] * nl, k_scales, v_scales, eps), {}


kv_norm_rope_insert_multilayer = entry("attention/norm_rope_insert_d128_rot128:multilayer", mode=_ml_mode,
                                       sizes=lambda mode: (8,), inputs=_ml_inputs)(_kv_norm_rope_insert_multilayer)
