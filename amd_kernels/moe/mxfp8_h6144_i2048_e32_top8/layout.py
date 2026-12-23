# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 routed-expert weight and E8M0 scale layouts (pure permutations of checkpoint bytes).

  W13      [E, I/16, 2 (gate, up), H/64, chunk 4, nlane 16, 16 B]  per-expert gate/up tile pairs
  W2       [E, H/16, I/64, chunk 4, nlane 16, 16 B]
  S13      [E, 2I/32, H/256, kblock 4, nlane 16, khalf 2, rowhalf 2]
  S2       [E, H/32, I/256, kblock 4, nlane 16, khalf 2, rowhalf 2]

Each 16-row x 128-K weight tile is 2 KB: two 64-K halves of 4 x 16-byte chunks per lane, in the
lane order of ``v_mfma_scale_f32_16x16x128_f8f6f4``. Each 32-row x 256-K scale block is one
256-byte tile of 64 dwords; a lane's dword holds the two row halves by two 128-K halves.
"""

import torch

H, I = 6144, 2048


def w13_layout(w: torch.Tensor) -> torch.Tensor:
    e = w.shape[0]
    assert tuple(w.shape) == (e, 2 * I, H) and w.dtype == torch.uint8
    return (w.view(e, 2, I // 16, 16, H // 64, 4, 16)
            .permute(0, 2, 1, 4, 5, 3, 6).contiguous()
            .view(e, 2 * I // 16, H // 64, 4, 16, 16))


def w2_layout(w: torch.Tensor) -> torch.Tensor:
    e = w.shape[0]
    assert tuple(w.shape) == (e, H, I) and w.dtype == torch.uint8
    return w.view(e, H // 16, 16, I // 64, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous()


def w13_scale_layout(s: torch.Tensor) -> torch.Tensor:
    e = s.shape[0]
    assert tuple(s.shape) == (e, 2 * I, H // 32) and s.dtype == torch.uint8
    return s.view(e, 2 * I // 32, 2, 16, H // 256, 2, 4).permute(0, 1, 4, 6, 3, 5, 2).contiguous()


def w2_scale_layout(s: torch.Tensor) -> torch.Tensor:
    e = s.shape[0]
    assert tuple(s.shape) == (e, H, I // 32) and s.dtype == torch.uint8
    return s.view(e, H // 32, 2, 16, I // 256, 2, 4).permute(0, 1, 4, 6, 3, 5, 2).contiguous()
