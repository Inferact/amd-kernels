# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entries of the N 4096 x K 1280 MXFP8 GEMM: weight preshuffle, row dispatch, warm-up."""

import torch

from amd_kernels.gemm.mxfp8_common import gemm as _common
from amd_kernels.gemm.mxfp8_decode_prequant import gemm as _decode
from amd_kernels.gemm.mxfp8_decode_prequant import gemm_swiglu_mxfp8 as _decode_swiglu
from amd_kernels.routes import Rows, small_gpu
from amd_kernels.warm_up import entry

from . import kernel as _kernel

N, K = _kernel.N, _kernel.K
KEY = "mxfp8_n4096_k1280"
LIMIT = 10.0
# Rows served below 256 CUs (128 CUs, README): from bf16, and from row-major codes
SMALL_GPU_ROWS = Rows((1, 32))
SMALL_GPU_PREQUANT_ROWS = Rows((17, 32))


def preshuffle_weight(weight: torch.Tensor, weight_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 codes [N, K] and E8M0 scales, [N, K / 32] or the checkpoint's 32 x 32 blocks [N / 32, K / 32] (expanded
    to one row each), -> the layouts the entries read (load time)."""
    assert tuple(weight.shape) == (N, K) and weight.dtype == torch.float8_e4m3fn and weight_scale.dtype == torch.uint8
    if tuple(weight_scale.shape) == (N // 32, K // 32):
        weight_scale = weight_scale.repeat_interleave(32, dim=0)
    assert tuple(weight_scale.shape) == (N, K // 32)
    return _common.preshuffle_mxfp8_weight(weight, weight_scale)


def serves(m: int, table=None) -> bool:
    """Whether the entry beat the served path at ``m`` rows (``kernel.py``); callers fall back where it did not."""
    r = _kernel.row(_kernel.LINEAR if table is None else table, m)
    return r is not None and r[2]


def _run_rows(table, x, weight, weight_scale):
    m = x.shape[0]
    r = _kernel.row(table, m)
    if r is None:
        return _common.mxfp8_linear(x, weight, weight_scale, torch.bfloat16)
    kind, _, _, cfg = r
    if kind == "fq":
        return _decode(x, None, weight, weight_scale, cfg, key=KEY)
    if kind == "shuf":
        codes, scale = _common.mxfp8_e4m3_quantize_shuffled(x, 16 * cfg.rt)
        return _decode(codes, scale, weight, weight_scale, cfg, layout="shuffled", rows=m, key=KEY)
    return _common.mxfp8_linear(x, weight, weight_scale, torch.bfloat16, config=_kernel.common_config(cfg))


def _mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    assert x.dim() == 2 and x.shape[1] == K and x.dtype == torch.bfloat16 and x.is_contiguous()
    return _run_rows(_kernel.LINEAR, x, weight, weight_scale)


def _mode(x, weight, weight_scale):
    return ()


def _sizes(mode):
    return tuple(row[1] for row in _kernel.LINEAR)


def _inputs(mode, n, x, weight, weight_scale):
    return (torch.zeros(n, K, dtype=torch.bfloat16, device=x.device), weight, weight_scale), {}


mxfp8_linear = entry("gemm/mxfp8_n4096_k1280", mode=_mode, sizes=_sizes, inputs=_inputs)(_mxfp8_linear)
mxfp8_linear.__doc__ = """``x @ W^T`` for a bf16 activation ``x`` [M, 1280] and a preshuffled MXFP8 weight (``preshuffle_weight``):
quantized per 1 x 32 block as ``reference.py`` says, bf16 [M, 4096] out. A fresh output per call; CUDA-graph safe
(static launch arguments, no host sync); deterministic. Rows above ``kernel.LINEAR``'s last run the common
dispatcher. Rows whose split-K sum runs in the last workgroup of a tile share one counter arena per device: one
launch at a time."""


def _prequant_mode(codes, scale, weight, weight_scale):
    return ()


def _prequant_inputs(mode, n, codes, scale, weight, weight_scale):
    dev = codes.device
    return (torch.zeros(n, K, dtype=torch.float8_e4m3fn, device=dev), torch.full((n, K // 32), 127, dtype=torch.uint8,
                                                                                 device=dev), weight, weight_scale), {}


def _mxfp8_linear_prequant(codes: torch.Tensor, scale: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor):
    assert codes.dim() == 2 and codes.shape[1] == K and codes.dtype == torch.float8_e4m3fn and codes.is_contiguous()
    assert scale.dtype == torch.uint8 and tuple(scale.shape) == (codes.shape[0], K // 32) and scale.is_contiguous()
    m = codes.shape[0]
    r = _kernel.row(_kernel.PREQUANT, m)
    if r is None:
        raise ValueError(f"no pre-quantized row above {_kernel.PREQUANT[-1][1]} rows: use AITER there")
    return _decode(codes, scale, weight, weight_scale, r[3], key=KEY)


mxfp8_linear_prequant = entry("gemm/mxfp8_n4096_k1280:prequant", mode=_prequant_mode, sizes=lambda mode: tuple(
    row[1] for row in _kernel.PREQUANT), inputs=_prequant_inputs)(_mxfp8_linear_prequant)
mxfp8_linear_prequant.__doc__ = """``A @ W^T`` for pre-quantized activations: E4M3 codes [M, 1280] and row-major E8M0 scales
[M, 40] (vLLM's ``QuantizedActivation``), bf16 [M, 4096] out. The same contract and safety as ``mxfp8_linear``."""


def warmup_mxfp8_linear(weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
    """Compile every row's variants and create the counter arena before graph capture (a first call inside a
    capture does not warm up)."""
    dev = weight.device
    for m in _sizes(()):
        mxfp8_linear(torch.zeros(m, K, dtype=torch.bfloat16, device=dev), weight, weight_scale)
    for row in _kernel.PREQUANT:
        mxfp8_linear_prequant(torch.zeros(row[1], K, dtype=torch.float8_e4m3fn, device=dev),
                              torch.full((row[1], K // 32), 127, dtype=torch.uint8, device=dev), weight, weight_scale)
    torch.cuda.synchronize(dev)


# The folder's protocol with ``gemm.mxfp8_common`` (``gemm._ROUTES``): its common-kernel rows, and its own
# entries for the row counts its table covers.
ROWS = {
    (N, K, "bf16"): tuple(
        (rows, _kernel.common_config(cfg)) for kind, rows, _, cfg in _kernel.LINEAR if kind == "common"
    )
}
LAUNCHERS = {}


def select(m: int, out_dtype: torch.dtype, allow_decode: bool):
    return _common.select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)


def linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, out_dtype: torch.dtype):
    """``mxfp8_linear``'s call where ``kernel.LINEAR`` has a row, else None (the common dispatcher)."""
    if out_dtype != torch.bfloat16 or not x.is_contiguous() or _kernel.row(_kernel.LINEAR, x.shape[0]) is None:
        return None
    return mxfp8_linear(x, weight, weight_scale)


def covers(m: int, prequant: bool = False) -> bool:
    """Whether the folder's row for ``m`` rows (bf16, or row-major codes with ``prequant``) beat the served path."""
    if small_gpu():
        return m in (SMALL_GPU_PREQUANT_ROWS if prequant else SMALL_GPU_ROWS)
    return serves(m, table=_kernel.PREQUANT if prequant else None)


def gemm(codes: torch.Tensor, scale: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
         out_dtype: torch.dtype):  # fmt: skip
    """``mxfp8_gemm``'s call on row-major codes and scales where ``kernel.PREQUANT`` has a row, else None."""
    if out_dtype != torch.bfloat16 or _kernel.row(_kernel.PREQUANT, codes.shape[0]) is None:
        return None
    return mxfp8_linear_prequant(codes, scale, weight, weight_scale)


def warmup(weight: torch.Tensor, weight_scale: torch.Tensor) -> None:
    warmup_mxfp8_linear(weight, weight_scale)
