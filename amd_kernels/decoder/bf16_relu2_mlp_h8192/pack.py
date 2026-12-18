# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Load-time weight layout: a (16 rows, 32 K) tile is 1 KB contiguous in MFMA lane order (lane l holds row l % 16 and
K 8 (l // 16) .. +8); the packed tensor keeps the shape and bytes of the row-major one."""
import torch


def pack_weight(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    assert w.dtype == torch.bfloat16 and n % 16 == 0 and k % 32 == 0
    return w.view(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(n, k)


def unpack_weight(wp: torch.Tensor) -> torch.Tensor:
    n, k = wp.shape
    return wp.view(n // 16, k // 32, 4, 16, 8).permute(0, 3, 1, 2, 4).contiguous().view(n, k)


def unpack_act(act: torch.Tensor, rows: int) -> torch.Tensor:
    """The packed intermediate [tiles, I / 32, 64, 8] -> [rows, I]."""
    tiles, ks = act.shape[:2]
    return act.view(tiles, ks, 4, 16, 8).permute(0, 3, 1, 2, 4).reshape(tiles * 16, ks * 32)[:rows]


def quantize_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MX: per 32 K of a row, e8m0 scale 2^(floor(log2(amax)) - 8), codes = e4m3(w / scale) (nearest, saturated
    at 448). Returns (codes uint8 [N, K], scales uint8 [N, K / 32])."""
    n, k = w.shape
    blocks = w.float().view(n, k // 32, 32)
    amax = blocks.abs().amax(-1).clamp_min(2.0 ** -126)
    e = (torch.floor(torch.log2(amax)) - 8).clamp(-127, 127)
    q = (blocks / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(n, k), (e + 127).to(torch.uint8)


def dequantize_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    v = codes.view(torch.float8_e4m3fn).float().view(n, k // 32, 32) * torch.exp2(scales.float() - 127)[..., None]
    return v.view(n, k).bfloat16()


def pack_mxfp8_weight(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 [N, K] codes + [N, K / 32] scales -> the kernel layouts: a (16 rows, 64 K) code tile is 1 KB, lane l (row
    l % 16, q = l // 16) holding K 8q .. 8q + 7 of both 32-K steps; scales [N / 16, K / 128, 16 rows, 4 steps]."""
    n, k = codes.shape
    c = codes.view(n // 16, 16, k // 64, 2, 4, 8).permute(0, 2, 4, 1, 3, 5).contiguous().view(n, k)
    s = scales.view(n // 16, 16, k // 128, 4).permute(0, 2, 1, 3).contiguous().view(n, k // 32)
    return c, s
