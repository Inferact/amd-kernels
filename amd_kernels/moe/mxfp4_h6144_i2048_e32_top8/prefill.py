# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed MXFP4 prefill path (H 6144, I 2048, E 32, top-8): MXFP4 input quant ->
128- or 256-row routing sort -> scale sort + tile map -> persistent gemm1 (standard SwiGLU +
e2m1 quant) -> gemm2 (routing-weighted BF16 partials). Deterministic (no output atomics)."""

import torch

from .common.epilogue import _NUM_XCDS

H, I, E, TOPK, BM = 6144, 2048, 32, 8, 256  # noqa: E741
_K = {}

GEMM2_N_SPLIT = 6
GEMM2_N_SPLIT_LARGE = 4
GEMM2_N_SPLIT_LARGE_FROM_TOKENS = 32768


def gemm2_n_split_for(n_tokens: int) -> int:
    return GEMM2_N_SPLIT_LARGE if n_tokens >= GEMM2_N_SPLIT_LARGE_FROM_TOKENS else GEMM2_N_SPLIT


def gemm2_grid(num_m_blocks: int, n_split: int) -> int:
    return (num_m_blocks * n_split + _NUM_XCDS - 1) // _NUM_XCDS * _NUM_XCDS


def _kernels(n_split: int, block_m: int = BM):
    key = (block_m, n_split)
    if key not in _K:
        from .gemm1_prefill import compile_moe_gemm1_mxfp4_h6144_i2048_persistent
        from .gemm2_prefill import compile_moe_gemm2_mxfp4_h6144_i2048

        _K[key] = (
            compile_moe_gemm1_mxfp4_h6144_i2048_persistent(H=H, I=I, E=E, BLOCK_M=block_m),
            compile_moe_gemm2_mxfp4_h6144_i2048(H=H, I=I, E=E, topk=TOPK, n_split=n_split,
                                                sort_block_m=block_m, block_m=block_m),
        )
    return _K[key]


def mxfp4_moe_prefill_routed(x, w, topk_weights, topk_ids, x_quant=None, block_m: int = BM, n_split=None):
    """Routing-weighted BF16 partials [n, TOPK, H] of the routed experts on ``block_m``-row tiles."""
    from .common.launch import _get_sort, _run_compiled
    from .common.scale_sort_tile_map import scale_sort_tile_map
    from .common.sort import SortBuffers
    from .common.tile_map import tile_map_grid
    from .quant import mxfp4_quant

    n = x.shape[0]
    dev = x.device
    bm = block_m
    if n_split is None:
        n_split = 8 if bm == 128 else gemm2_n_split_for(n)
    g1, g2 = _kernels(n_split, bm)
    stream = torch.cuda.current_stream()
    xq, xs = mxfp4_quant(x) if x_quant is None else x_quant
    b = SortBuffers.allocate(n, E, TOPK, bm, dev)
    _run_compiled(_get_sort(E, TOPK, bm),
                  *b.launch_args(topk_ids.to(torch.int32).contiguous(), topk_weights.contiguous(), n))
    a_s = torch.empty((((b.sorted_ids.shape[0] + 31) // 32) * 32, H // 32), dtype=torch.uint8, device=dev)
    grid1 = tile_map_grid(b.max_sorted // bm, I)
    tile_map = torch.empty((grid1 + 1,), dtype=torch.int32, device=dev)
    scale_sort_tile_map(xs, b.sorted_ids, b.sorted_expert_ids, b.num_valid_ids, a_s, tile_map, grid1, n, bm, a_group_bj=0)
    rows = b.max_sorted
    hq = torch.empty((rows, I // 2), dtype=torch.uint8, device=dev)
    hs = torch.empty((rows * (I // 32),), dtype=torch.uint8, device=dev)
    _run_compiled(
        g1,
        xq.view(-1),
        w.w13_prefill.data.view(torch.uint8).view(torch.int64).view(-1),
        hq.view(-1),
        a_s.view(-1),
        w.w13_scale.view(torch.uint8).view(-1),
        hs,
        b.sorted_ids,
        b.sorted_expert_ids,
        n,
        rows // bm,
        int(a_s.numel()),
        tile_map,
        grid1,
        stream,
    )
    nmb = rows // bm
    partials = torch.empty((n * TOPK, H), dtype=torch.bfloat16, device=dev)
    _run_compiled(
        g2,
        hq.view(-1),
        w.w2.data.view(torch.uint8).view(torch.int64).view(-1),
        partials.view(-1),
        hs,
        w.w2_scale.view(torch.uint8).view(-1),
        b.sorted_ids,
        b.sorted_expert_ids,
        b.sorted_weights,
        b.num_valid_ids,
        n,
        nmb,
        gemm2_grid(nmb, n_split),
        stream,
    )
    return partials.view(n, TOPK, H)
