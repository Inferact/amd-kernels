# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed W4A4 (MXFP4) MoE prefill kernels (H 6144, I 3072, E 128, top-4):
MXFP4 input quant -> 256-row routing sort -> scale sort + tile map -> persistent
gemm1 (SwiGLU-OAI + e2m1 quant) -> gemm2 (routing-weighted bf16 partials) ->
fixed-order top-k sum. Deterministic (no atomics into outputs)."""

import torch

from .common.epilogue import _NUM_XCDS

H, I, E, TOPK, BM = 6144, 3072, 128, 4, 256  # noqa: E741
_K = {}

_TILE_MAP_GROUP_BJ = 8
_TILE_MAP_GROUP_FROM = 4096
GEMM2_N_SPLIT = 6
GEMM2_N_SPLIT_LARGE = 4
GEMM2_N_SPLIT_LARGE_FROM_TOKENS = 32768


def gemm2_n_split_for(n_tokens: int) -> int:
    return (
        GEMM2_N_SPLIT_LARGE
        if n_tokens >= GEMM2_N_SPLIT_LARGE_FROM_TOKENS
        else GEMM2_N_SPLIT
    )


def gemm2_grid(num_m_blocks: int, n_split: int) -> int:
    return (num_m_blocks * n_split + _NUM_XCDS - 1) // _NUM_XCDS * _NUM_XCDS


def _kernels(n_split: int):
    if n_split not in _K:
        from .gemm1_prefill_h6144_i3072_persistent import (
            compile_moe_gemm1_mxfp4_h6144_i3072_persistent,
        )
        from .gemm2_prefill_h6144_i3072 import compile_moe_gemm2_mxfp4_h6144_i3072

        _K[n_split] = (
            compile_moe_gemm1_mxfp4_h6144_i3072_persistent(H=H, I=I, E=E, BLOCK_M=BM),
            compile_moe_gemm2_mxfp4_h6144_i3072(
                H=H, I=I, E=E, topk=TOPK, n_split=n_split, sort_block_m=BM
            ),
        )
    return _K[n_split]


def w13_scales_interleaved(layer) -> torch.Tensor:
    s = getattr(layer, "_mx4_w13s_il", None)
    if s is None:
        from .gemm1_prefill_h6144_i3072_persistent import interleave_w13_scales

        s = interleave_w13_scales(layer.w13_weight_scale.data.view(torch.uint8))
        layer._mx4_w13s_il = s
    return s


def mxfp4_moe_prefill(
    x: torch.Tensor,
    layer,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling: float,
    *,
    return_partials: bool = False,
    x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``routed_scaling * sum_k topk_weights[:, k] * expert_{topk_ids[:, k]}(x)``,
    bf16 [n, H] (or bf16 [n, TOPK, H] when ``return_partials``)."""
    from .common.launch import _get_sort, _run_compiled
    from .common.reduce_norm import reduce_moe_partials
    from .common.scale_sort_tile_map import scale_sort_tile_map
    from .common.sort import SortBuffers
    from .common.tile_map import tile_map_grid
    from .quant import mxfp4_quant

    n = x.shape[0]
    dev = x.device
    n_split = gemm2_n_split_for(n)
    g1, g2 = _kernels(n_split)
    stream = torch.cuda.current_stream()
    xq, xs = mxfp4_quant(x) if x_quant is None else x_quant
    b = SortBuffers.allocate(n, E, TOPK, BM, dev)
    w = topk_weights.float()
    if routed_scaling != 1.0:
        w = w * routed_scaling
    _run_compiled(
        _get_sort(E, TOPK, BM),
        *b.launch_args(topk_ids.to(torch.int32).contiguous(), w.contiguous(), n),
    )
    a_s = torch.empty(
        ((b.sorted_ids.shape[0] + 31) // 32 * 32, H // 32),
        dtype=torch.uint8,
        device=dev,
    )
    grid1 = tile_map_grid(b.max_sorted // BM, I)
    tile_map = torch.empty((grid1 + 1,), dtype=torch.int32, device=dev)
    grouped = n >= _TILE_MAP_GROUP_FROM
    scale_sort_tile_map(
        xs,
        b.sorted_ids,
        b.sorted_expert_ids,
        b.num_valid_ids,
        a_s,
        tile_map,
        grid1,
        n,
        BM,
        a_group_bj=_TILE_MAP_GROUP_BJ if grouped else 0,
    )
    rows = b.max_sorted
    hq = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    hs = torch.empty((rows * (I // 32),), dtype=torch.uint8, device=dev)
    _run_compiled(
        g1,
        xq.view(-1),
        layer.w13_weight.data.view(torch.uint8).view(torch.int64).view(-1),
        hq.view(-1),
        a_s.view(-1),
        w13_scales_interleaved(layer).view(-1),
        hs,
        b.sorted_ids,
        b.sorted_expert_ids,
        n,
        rows // BM,
        int(a_s.numel()),
        tile_map,
        grid1,
        stream,
    )
    nmb = rows // BM
    partials = torch.empty((n * TOPK, H), dtype=torch.bfloat16, device=dev)
    _run_compiled(
        g2,
        hq.view(-1),
        layer.w2_weight.data.view(torch.uint8).view(torch.int64).view(-1),
        partials.view(-1),
        hs,
        layer.w2_weight_scale.data.view(torch.uint8).view(-1),
        b.sorted_ids,
        b.sorted_expert_ids,
        b.sorted_weights,
        b.num_valid_ids,
        n,
        nmb,
        gemm2_grid(nmb, n_split),
        stream,
    )
    partials = partials.view(n, TOPK, H)
    return partials if return_partials else reduce_moe_partials(partials)
