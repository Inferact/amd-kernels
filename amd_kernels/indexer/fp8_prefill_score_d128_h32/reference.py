# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch contract of the FP8 prefill indexer scorer: ``score_rows`` = ``reference_logits`` on every row's window.

Inputs are the staged FP8 index tensors the serving stack gathers from the shuffled page cache:

- ``q_codes`` float8_e4m3fn [rows, 32, 128] (raw e4m3 codes; per-head scale and softmax / head scale are folded into
  ``weights`` by the query RoPE + quant kernel) and ``weights`` fp32 [rows, 32];
- ``k_codes`` float8_e4m3fn [tokens, 128] (contiguous, one fp8 code per element) and ``k_scale`` fp32 [tokens];
- ``ks`` / ``ke`` int32 [rows]: the row's key window ``[ks, ke)``.

``logit[r, n] = sum_h weights[r, h] * relu(sum_d q_codes[r, h, d] * k_codes[n, d]) * k_scale[n]`` for
``ks[r] <= n < ke[r]``, with the codes as fp32 and fp32 accumulation. The kernel stores whole 16-key tiles, so
positions outside the window are unspecified (the reference leaves them NaN). The kernel and ``logits_reference``
agree to ``LOGIT_RTOL`` of ``max(|logit|, 1)`` (fp32 summation order differs: the kernel sums the heads in the MFMA
lane-group order).
"""

import torch

TOPK = 2048
LOGIT_RTOL = 2e-3


def logits_reference(q_codes, weights, k_codes, k_scale, ks, ke):
    """fp32 logits [rows, tokens]; positions outside each row's window are NaN."""
    rows = q_codes.shape[0]
    q = q_codes.float()
    k = k_codes.float()
    w = weights.float()
    s = k_scale.float()
    out = torch.full((rows, k.shape[0]), float("nan"), dtype=torch.float32, device=q.device)
    for r in range(rows):
        lo, hi = int(ks[r]), int(ke[r])
        if hi > lo:
            dots = torch.einsum("hd,nd->hn", q[r], k[lo:hi])
            out[r, lo:hi] = (w[r][:, None] * torch.relu(dots)).sum(0) * s[lo:hi]
    return out
