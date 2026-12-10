# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Served-shape inputs: per-rank local top-2048 candidates with ties, narrow tails, -inf padding and dead slots."""
import torch

K = 2048
SERVED_ROWS = (1, 12, 24, 40, 65, 80, 128, 192, 256)
PAGE, STRIDE, BLOCKS = 64, 72, 64


def make_plane(seed, rank, rows, ties):
    g = torch.Generator().manual_seed(seed * 1009 + rank)
    scores = torch.randn(rows, K, generator=g) * 4
    if ties == 2:
        scores = torch.ones(rows, K)
    elif ties:
        scores = scores.round()
    if ties == 6 and rank == 0:
        scores = scores + 100.0
    if ties == 3 or ties == 4:
        special = torch.tensor([0.0, -0.0, float("inf"), float("-inf")] + ([float("nan")] if ties == 4 else []))
        where = torch.rand(rows, K, generator=g) < 0.02
        scores = torch.where(where, special[torch.randint(0, len(special), (rows, K), generator=g)], scores)
    if ties >= 7:  # a long context: a plane's top-2048 is a narrow tail, inside one bin of the kernel's histogram
        scores = 1 + torch.rand(rows, K, generator=g) / 4
    if ties == 8:  # few distinct scores; the highest, in the top sub-bin of its bin, holds 511, 512 or 513 keys
        row = torch.arange(rows).unsqueeze(1)
        top = torch.arange(K) < 511 + (row + rank * (row // 3)) % 3
        scores = torch.where(top, 1.5 - 2.0**-10, 1 + (scores * 32).floor() / 256)
    if ties == 9:  # the lowest bin that holds scores
        scores = torch.where(torch.rand(rows, K, generator=g) < 0.01, float("nan"), scores * -2.6e38)
    if ties == 11:  # keys at or above the highest cut: 2048 (the lowest is the threshold), 2047, or 2049 with ties
        row = torch.arange(rows).unsqueeze(1)
        col = torch.arange(K)
        thr = 1.125 + 2.0**-8
        if rank % 2:
            top = 511 - ((rank == 1) & (row % 3 == 1)).int()
            scores = torch.where(col < top, 1.25, torch.where(col == top, thr, 1.125))
        else:
            scores = torch.where(col < 512, 1.125, 1.0).expand(rows, K).clone()
            if rank == 0:
                scores[:, 0] = torch.where(row[:, 0] % 3 == 2, thr, 1.125)
        scores = scores.gather(1, torch.rand(rows, K, generator=g).argsort(1))
    if ties in (5, 6, 7, 8, 11):
        live = torch.full((rows, 1), K)
    elif ties == 10:  # short contexts: a plane fits in the push block; rows of 2047, 2048 or 2049 scores, and of random counts
        row = torch.arange(rows).unsqueeze(1)
        live = torch.randint(0, 513, (rows, 1), generator=g)
        live = torch.where(row % 2 == 0, 256 + (rank == 0) * (row // 2 % 3 - 1), live)
    else:
        live = torch.randint(K // 3, K + 1, (rows, 1), generator=g)
    dead = torch.rand(rows, K, generator=g).argsort(1) >= live
    scores = scores.masked_fill(dead, float("-inf"))
    idx = torch.rand(rows, K, generator=g).argsort(1)[:, :K].to(torch.int32) % (PAGE * BLOCKS)
    idx = torch.where(dead, -1, idx).to(torch.int32)
    return scores, idx


def make_block_table(seed, rows):
    g = torch.Generator().manual_seed(seed + 77)
    return torch.randint(0, 1 << 20, (rows, BLOCKS), generator=g, dtype=torch.int32)
