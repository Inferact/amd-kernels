# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Test inputs: FP8 index caches, block tables, quantized query rows, causal row bounds."""

import pytest
import torch

HEADS = 32
PAGE = 64
ROW_BYTES = 132
PAGE_BYTES = 8448


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def pack_pages(codes: torch.Tensor, scales: torch.Tensor, page_stride: int = PAGE_BYTES) -> torch.Tensor:
    """codes e4m3fn [pages, 64, 128] and scales fp32 [pages, 64] -> cache view [pages, 64, 132]."""
    pages = codes.shape[0]
    flat = torch.zeros((pages, page_stride), dtype=torch.uint8, device=codes.device)
    shuf = codes.view(torch.uint8).reshape(pages, 4, 16, 8, 16).permute(0, 1, 3, 2, 4).reshape(pages, 8192)
    flat[:, :8192] = shuf
    flat[:, 8192:8448] = scales.contiguous().view(torch.uint8).reshape(pages, 256)
    return flat.as_strided((pages, PAGE, ROW_BYTES), (page_stride, ROW_BYTES, 1))


def make_inputs(num_seqs: int, query_len: int, width: int, lengths=None, seed: int = 0,
                page_stride: int = PAGE_BYTES, hot=(), positive_weights: bool = False, tied: bool = False):
    assert width % PAGE == 0
    gen = torch.Generator(device="cuda").manual_seed(seed)
    blocks = width // PAGE
    pages = num_seqs * blocks
    rows = num_seqs * query_len
    table = torch.randperm(pages, generator=gen, device="cuda", dtype=torch.int32).reshape(num_seqs, blocks)
    k = torch.randn((pages, PAGE, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    if tied:
        k[:] = 0.5
        scales = torch.full((pages, PAGE), 0.25, device="cuda")
    else:
        scales = (torch.rand((pages, PAGE), generator=gen, device="cuda") * 0.5 + 0.05)
    for first, last, add in hot:
        for s in range(num_seqs):
            scales[table[s, first // PAGE : last // PAGE].long()] *= 1.0 + add
    cache = pack_pages(k, scales, page_stride)
    q = torch.randn((rows, HEADS, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn(rows, HEADS, device="cuda", generator=gen) * 0.2
    if positive_weights:
        weights = weights.abs()
    if lengths is None:
        lengths = torch.randint(width // 2, width + 1, (num_seqs,), device="cuda", generator=gen).tolist()
    r = torch.arange(query_len, device="cuda")
    ends = (torch.tensor(lengths, device="cuda")[:, None] - (query_len - 1 - r)[None, :]).clamp(min=0).reshape(-1)
    return dict(
        q_payload=q,
        weights=weights,
        cache=cache,
        block_table=table,
        query_start_loc=torch.arange(num_seqs + 1, dtype=torch.int32, device="cuda") * query_len,
        row_ends=ends.int(),
        max_query_len=query_len,
    )
