# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Logits and windows of the top-512 tests: the top-2048 package's distributions, windows around this package's K and
list capacity, and the DSv4.1 prefill shape (a chunk's rows over a ~72K-key causal window)."""
import torch

from tests.indexer.mxfp4_prefill_topk_d128_h32_top2048.inputs import make_logits, require_gfx950  # noqa: F401
from tests.indexer.mxfp4_prefill_topk_d128_h32_top2048.inputs import make_windows as _make_windows

K = 512
CAP = 2048


def make_windows(rows: int, width: int, kind: str = "causal", device="cuda"):
    """int32 (ks, ke) [rows]: ``causal`` / ``requests`` as the top-2048 tests; ``mixed`` window lengths around K and the
    list capacity."""
    if kind != "mixed":
        return _make_windows(rows, width, kind, device)
    lens = [0, 1, 2, K - 1, K, K + 1, CAP - 1, CAP, CAP + 1, CAP + 64, 3 * CAP, 1000, 4999, 20000]
    ks, ke = [], []
    for r in range(rows):
        n = min(lens[r % len(lens)], width - 70)
        lo = (r * 37) % (width - n - 64)
        ks.append(lo)
        ke.append(lo + n)
    return torch.tensor(ks, dtype=torch.int32, device=device), torch.tensor(ke, dtype=torch.int32, device=device)
