# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Inputs of the eight-rank Ergo boundary all-reduce at served shapes, identical on every rank (the oracle needs all
partials)."""
import torch

H = 8192
WORLD = 8
EPS = 1e-12
SERVED_ROWS = (1, 9, 18, 36, 72, 144, 288, 576, 1024)


def rand(shape, seed, dev, scale=1.0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(dev, dtype)


def make(m, seed, dev, world=WORLD):
    """(branch partials, shared partials, residual, post_weight, branch_coef, residual_coef, next_weight,
    shared_scale)."""
    parts = [rand((m, H), seed * 100 + r, dev, 0.7) for r in range(world)]
    shared = [rand((m, H), seed * 100 + 10 + r, dev, 0.4) for r in range(world)]
    residual = rand((m, H), seed * 100 + 20, dev, 3.0, torch.float32)
    f32 = torch.float32
    post_w = 1.0 + rand((H,), seed * 100 + 21, dev, 0.2, f32)
    bc = 0.5 + rand((H,), seed * 100 + 22, dev, 0.1, f32)
    rc = 1.0 + rand((H,), seed * 100 + 23, dev, 0.1, f32)
    next_w = 1.0 + rand((H,), seed * 100 + 24, dev, 0.2, f32)
    sscale = 0.3 + rand((H,), seed * 100 + 25, dev, 0.1, f32)
    return parts, shared, residual, post_w, bc, rc, next_w, sscale
