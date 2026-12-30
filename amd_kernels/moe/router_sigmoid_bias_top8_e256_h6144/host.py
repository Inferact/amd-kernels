# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the router: the load-time gate layout, the output buffers, the workspace, the warm-up."""
import struct
from dataclasses import dataclass

import torch

from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel
from .reference import E, H, NS, TOPK, shuffle_weight, sorted_rows, unshuffle_weight

MAX_TOKENS = kernel.MAX_M
BLOCKS = (16, 32)
NO_SORT_BLOCK_M = 32  # the launch without the sort ignores the row block: one compile key


def supports(w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    ok = tuple(w.shape) == (E, H) and w.dtype == torch.bfloat16 and w.is_contiguous()
    return ok and (bias is None or (tuple(bias.shape) == (E,) and bias.dtype == torch.float32 and bias.is_contiguous()))


def shuffle_weight_(w: torch.Tensor) -> torch.Tensor:
    """``shuffle_weight`` in place: ``w`` keeps its storage and holds the kernel's layout."""
    return w.copy_(shuffle_weight(w))


@dataclass
class Routing:
    """One call's outputs (``reference.py``): the top-8 (``topk_weights`` fp32, ``topk_ids`` int32, [n, 8]), the expert
    sort in ``block_m``-row blocks (``ids``, ``weights``, ``block_experts``, ``num_valid`` [2]), the MXFP8 rows
    (``codes`` [n, 6144], ``scales`` [n, 192], uint8), the scales at the sorted rows (``sorted_scales`` [rows, 192]) and
    the zeroed accumulation buffer (``accumulator`` bf16 [n, 6144] or None). Without the sort, the sort's fields, the
    sorted scales and the accumulator are None."""

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    ids: torch.Tensor | None
    weights: torch.Tensor | None
    block_experts: torch.Tensor | None
    num_valid: torch.Tensor | None
    codes: torch.Tensor
    scales: torch.Tensor
    sorted_scales: torch.Tensor | None
    accumulator: torch.Tensor | None
    block_m: int


def make_routing(n: int, device, block_m: int = 32, accumulator: torch.Tensor | bool = True,
                 sort: bool = True) -> Routing:
    """Output buffers of one call of ``n`` rows (``accumulator``: the buffer to zero, True: a new one, False: none;
    ``sort=False``: no sort and no accumulator)."""
    i32, u8, f32 = torch.int32, torch.uint8, torch.float32
    if not sort:
        return Routing(torch.empty(n, TOPK, dtype=f32, device=device), torch.empty(n, TOPK, dtype=i32, device=device),
                       None, None, None, None, torch.empty(n, H, dtype=u8, device=device),
                       torch.empty(n, NS, dtype=u8, device=device), None, None, NO_SORT_BLOCK_M)
    rows = sorted_rows(n, block_m)
    if accumulator is True:
        accumulator = torch.empty(n, H, dtype=torch.bfloat16, device=device)
    return Routing(torch.empty(n, TOPK, dtype=f32, device=device), torch.empty(n, TOPK, dtype=i32, device=device),
                   torch.empty(rows, dtype=i32, device=device), torch.empty(rows, dtype=f32, device=device),
                   torch.empty(rows // block_m, dtype=i32, device=device), torch.empty(2, dtype=i32, device=device),
                   torch.empty(n, H, dtype=u8, device=device), torch.empty(n, NS, dtype=u8, device=device),
                   # whole 32-row scale tiles
                   torch.empty(-(-rows // 32) * 32, NS, dtype=u8, device=device),
                   None if accumulator is False else accumulator, block_m)


_WORK: dict = {}


def _workspace(device, mt: int, sort: bool):
    """The hand-off words of one (device, row tier, mode) and the epoch words (zero, never reset: each call advances
    each by one). A call writes every word another workgroup polls; only a call with the sort publishes routes and
    rows, so each mode has its own. Per device, not per stream: graph capture runs on its own stream."""
    key = (device.index, mt, sort)
    ws = _WORK.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the router's first call of a row tier allocates its workspace: warm it up before "
                               "graph capture")
        ws = _WORK[key] = (torch.zeros(kernel.partial_bytes(mt), dtype=torch.uint8, device=device),
                           torch.zeros(kernel.MAX_GRID, dtype=torch.int32, device=device))
    return ws


def _route(x, w, bias, routed_scaling_factor=1.0, *, expert_offset: int = 0, block_m: int = 32,
           out: Routing | None = None, sort: bool = True):
    """The routing of ``x`` bf16 [n, 6144] (n <= 64) over 256 experts the rank holds: gate ``w`` in
    ``shuffle_weight``'s layout, fp32 correction ``bias`` [256]; ``Routing`` (``out`` when given, made by
    ``make_routing(n, .., sort=sort)``). ``sort=False`` leaves out the expert sort, for experts that take the top-8 and
    the row-major MXFP8 rows themselves (expert-parallel dispatch). One launch, deterministic, no atomics into outputs,
    CUDA-graph safe; one call at a time per device (the workspace). ``expert_offset`` is the family's argument: 0
    with the sort, without effect otherwise."""
    n = x.shape[0]
    assert expert_offset == 0 or not sort, "every expert is local"
    assert x.ndim == 2 and x.shape[1] == H and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert supports(w, bias) and x.device == w.device and 1 <= n <= MAX_TOKENS
    if out is None:
        out = make_routing(n, x.device, block_m, sort=sort)
    assert (out.ids is not None) == sort and out.topk_ids.shape == (n, TOPK) and out.codes.shape == (n, H)
    bm = out.block_m
    rows = out.ids.numel() if sort else 0
    assert not sort or (bm in BLOCKS and rows == sorted_rows(n, bm))
    acc = out.accumulator
    assert acc is None or (acc.shape == (n, H) and acc.dtype == torch.bfloat16 and acc.is_contiguous())
    mt = (n + 15) // 16
    part, flags = _workspace(x.device, mt, sort)
    scale = struct.unpack("<i", struct.pack("<f", routed_scaling_factor))[0]
    fn = kernel.compile_route(mt, bm, acc is not None, sort)
    sorted_out = ((out.sorted_scales, out.ids, out.weights, out.block_experts, out.num_valid) if sort else
                  (out.scales,) * 5)  # not written without the sort
    _run_compiled(fn, x.data_ptr(), w.data_ptr(), bias.data_ptr(), part.data_ptr(), flags.data_ptr(),
                  out.codes.data_ptr(), out.scales.data_ptr(), sorted_out[0].data_ptr(),
                  (out.codes if acc is None else acc).data_ptr(), out.topk_weights.data_ptr(), out.topk_ids.data_ptr(),
                  *(t.data_ptr() for t in sorted_out[1:]), n, scale, rows, torch.cuda.current_stream())
    return out


WARM_UP_TOKENS = (16, 32, 48, 64)


def _mode(x, w, bias, routed_scaling_factor=1.0, *, expert_offset=0, block_m=32, out=None, sort=True):
    if not sort:
        return (NO_SORT_BLOCK_M, False, False)
    return (out.block_m if out is not None else block_m, out is None or out.accumulator is not None, True)


def _inputs(mode, n, x, w, bias, routed_scaling_factor=1.0, **_):
    bm, zero, sort = mode
    return (torch.zeros(n, H, dtype=torch.bfloat16, device=x.device), w, bias, routed_scaling_factor), {
        "out": make_routing(n, x.device, bm, zero, sort=sort), "sort": sort}


router_sigmoid_bias_top8_e256_h6144 = entry(
    "moe/router_sigmoid_bias_top8_e256_h6144", mode=_mode, sizes=lambda mode: WARM_UP_TOKENS, inputs=_inputs)(_route)

__all__ = ["MAX_TOKENS", "Routing", "make_routing", "router_sigmoid_bias_top8_e256_h6144", "shuffle_weight",
           "shuffle_weight_", "supports", "unshuffle_weight"]
