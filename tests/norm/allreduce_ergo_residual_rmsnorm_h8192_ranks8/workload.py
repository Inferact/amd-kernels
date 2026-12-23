# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Inputs of the eight-rank Ergo boundary all-reduce at served shapes, identical on every rank (the oracle needs all
partials)."""
import torch

H = 8192
WORLD = 8
EPS = 1e-12
# decode / verify steps (7 or 9 rows a sequence, CUDA graph sizes up to 512) and prefill chunks; 300 and 4100 rows
# give workgroups unequal row counts; 32768 is the kernel's limit (MAX_ROWS)
SERVED_ROWS = (1, 7, 14, 28, 56, 63, 64, 72, 112, 144, 224, 256, 288, 300, 512, 1024)
PREFILL_ROWS = (2048, 4100, 32768)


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


def make_down(m, seed, dev):
    """The ranks' (non-negative intermediates [m, 1024], down shards [8192, 1024]) of the shared expert, bf16."""
    acts = [rand((m, H // WORLD), seed * 100 + 30 + r, dev).square() for r in range(WORLD)]
    downs = [rand((H, H // WORLD), seed * 100 + 40 + r, dev, 1 / 64) for r in range(WORLD)]
    return acts, downs
