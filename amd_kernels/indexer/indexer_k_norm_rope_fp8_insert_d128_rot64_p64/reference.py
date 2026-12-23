# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch contract of the indexer key LayerNorm + interleaved RoPE + e4m3 page-cache insert.

Per 128-dim key row ``k`` (bf16): fp32 LayerNorm (mean and population variance over the 128 dims, ``rstd =
rsqrt(var + eps)``, affine ``w``, ``b`` fp32), then interleaved (GPT-J) RoPE on the 64 dims at ``rot_start`` (pair
``(2j, 2j + 1)`` by cos | sin of ``cos_sin_cache[position]``, first 32 columns cos), in fp32 with no bf16 rounding.
Then one ue8m0 scale per token, ``exp2(ceil(log2(max(amax, 1e-4) / 448)))`` from the float bits of
``max(amax, 1e-4) / 448``, and the e4m3fn (RNE, saturated +-448) codes ``clamp(x / scale, -448, 448)``.

Cache layout: uint8 ``[pages, 64, 132]`` (page stride >= 8448 bytes). Bytes ``0..8191`` hold the 64 tokens' 128
e4m3 dims in 16x16 shuffled tiles — page offset ``token_tile * 2048 + col_tile * 256 + token_in_tile * 16 +
col_in_tile`` for token ``slot % 64`` and dim ``d`` — and bytes ``8192..8447`` hold 64 fp32 token scales.
"""

import torch

DIM = 128
ROT = 64
PAGE = 64
PAGE_BYTES = 8448
FP8_MAX = 448.0
FLOOR = 1e-4


def layer_norm_rope(k, positions, cos_sin_cache, norm_w, norm_b, eps, rot_start=0):
    """fp32 normed + roped keys ``[n, 128]`` (no bf16 rounding)."""
    x = k.float()
    mean = x.mean(-1, keepdim=True)
    diff = x - mean
    var = (diff * diff).mean(-1, keepdim=True)
    rstd = torch.rsqrt(var + torch.tensor(eps, dtype=torch.float32, device=k.device))
    y = diff * rstd * norm_w.float() + norm_b.float()
    cs = cos_sin_cache[positions].float()
    cos, sin = cs[:, : ROT // 2], cs[:, ROT // 2 : ROT]
    even = y[:, rot_start : rot_start + ROT : 2]
    odd = y[:, rot_start + 1 : rot_start + ROT : 2]
    out = y.clone()
    out[:, rot_start : rot_start + ROT : 2] = even * cos - odd * sin
    out[:, rot_start + 1 : rot_start + ROT : 2] = odd * cos + even * sin
    return out


def fp8_ue8m0_quant(x):
    """fp32 ``[n, 128]`` -> (e4m3fn codes, fp32 scale ``[n]``)."""
    amax = x.abs().amax(-1, keepdim=True)
    ratio = torch.maximum(amax, torch.tensor(FLOOR, dtype=torch.float32, device=x.device)) / FP8_MAX
    exp_bits = (ratio.view(torch.int32) + 0x7FFFFF) & 0x7F800000
    scale = exp_bits.view(torch.float32)
    codes = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return codes, scale.squeeze(-1)


def page_value_offsets(slots: torch.Tensor) -> torch.Tensor:
    """Byte offsets in a flat page cache (8448 B pages) of the 8 x 16 shuffled bytes of each token slot -> [m, 8, 16]."""
    pg, off = slots // PAGE, slots % PAGE
    tt, tin = off // 16, off % 16
    col = torch.arange(8, device=slots.device)[None, :, None] * 256
    row = torch.arange(16, device=slots.device)[None, None, :]
    return pg[:, None, None] * PAGE_BYTES + tt[:, None, None] * 2048 + col + tin[:, None, None] * 16 + row


def indexer_k_norm_rope_insert_ref(
    k: torch.Tensor,  # [n, 128] bf16
    positions: torch.Tensor,  # [n] int64
    cos_sin_cache: torch.Tensor,  # [rows, 64] fp32 or bf16
    norm_w: torch.Tensor,  # [128] fp32
    norm_b: torch.Tensor,  # [128] fp32
    eps: float,
    slot_mapping: torch.Tensor,  # [n] int64, < 0 skips
    cache: torch.Tensor,  # [pages, 64, 132] uint8
    rot_start: int = 0,
):
    """Returns (cache copy, mask of pages/rows written as a bool ``[pages, 64]`` mask)."""
    assert rot_start in (0, 64)
    y = layer_norm_rope(k, positions, cos_sin_cache, norm_w, norm_b, eps, rot_start)
    codes, scale = fp8_ue8m0_quant(y)
    out = cache.clone()
    pages = out.shape[0]
    written = torch.zeros((pages, PAGE), dtype=torch.bool, device=k.device)
    keep = slot_mapping >= 0
    slots = slot_mapping[keep].long()
    if slots.numel():
        flat = out.reshape(-1).view(torch.uint8)
        offs = page_value_offsets(slots).reshape(-1)
        flat[offs] = codes[keep].view(torch.uint8).reshape(-1)
        flat_f = out.reshape(-1).view(torch.uint8).view(torch.float32)
        off = slots % PAGE
        flat_f[slots // PAGE * (PAGE_BYTES // 4) + 2048 + off] = scale[keep]
        written[slots // PAGE, off] = True
    return out, written
