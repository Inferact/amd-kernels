# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference for the FP8 paged index scorer + per-row top-2048: the contract the kernel meets.

Operands:

- Query rows ``q_payload`` ``[rows, 32, 128]`` float8_e4m3fn (raw e4m3 codes; the per-head scale is folded into
  ``weights`` by the query RoPE + quant kernel) and ``weights`` ``[rows, 32]`` fp32 already including the query scale,
  softmax scale and ``n_heads ** -0.5``.
- Index cache pages ``[pages, 64, 132]`` uint8 with page stride >= 8448 bytes: bytes ``0..8191`` hold the 64 tokens'
  128-dim e4m3 keys in 16x16 shuffled tiles (``token_tile * 2048 + col_tile * 256 + token_in_tile * 16 +
  col_in_tile`` for token ``slot`` and dim ``d``), bytes ``8192..8447`` hold 64 fp32 per-token scales (offsets
  ``8192 + slot * 4``).
- ``block_table`` ``[B, max_blocks]`` int32: key ``j`` of sequence ``b`` is slot ``j % 64`` of page
  ``block_table[b, j // 64]``. ``query_start_loc`` ``[B + 1]`` int32 maps sequence ``b`` to rows
  ``query_start_loc[b] .. query_start_loc[b + 1] - 1``; ``row_ends`` ``[rows]`` int32 is each row's exclusive key
  bound (local keys; causal across a sequence's speculative rows).

Scores: ``logit[r, j] = sum_h weights[r, h] * relu(sum_d q[r, h, d] * k[j, d]) * k_scale[j]`` for ``j < row_ends[r]``
with ``q``, ``k`` and ``k_scale`` the e4m3 codes (as fp32) and the per-token fp32 scale, accumulated in fp32. The
kernel's MFMA head-fold order and ``logits_reference`` (fp32 matmul) agree to ``LOGIT_RTOL`` of ``max(|logit|, 1)``.

Selection: ``indices`` ``[rows, 2048]`` int32 and ``scores`` ``[rows,
2048]`` fp32 of the ``min(n, 2048)`` largest logits, ``-1`` / ``-inf`` past them; the order is unspecified but fixed
(two runs agree bit for bit); ``check_selection`` checks distinctness, bounds, exact multiset against the kernel's own
logits and within ``LOGIT_RTOL`` against ``logits_reference``.
"""

import torch

TOPK = 2048
HEADS = 32
HEAD_DIM = 128
PAGE = 64
PAGE_BYTES = 8448
LOGIT_RTOL = 2e-3


def decode_pages(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw cache ``[pages, 64, 132]`` uint8 (page stride >= 8448) -> fp32 key codes ``[pages, 64, 128]`` and scales
    ``[pages, 64]``."""
    pages, stride = cache.shape[0], cache.stride(0)
    raw = torch.as_strided(cache, (pages, PAGE_BYTES), (stride, 1), cache.storage_offset())
    vals = raw[:, :8192].reshape(pages, 4, 8, 16, 16).permute(0, 1, 3, 2, 4).reshape(pages, PAGE, HEAD_DIM)
    codes = vals.contiguous().view(torch.float8_e4m3fn).float()
    scales = raw[:, 8192:].contiguous().view(torch.float32).reshape(pages, PAGE)
    return codes, scales


def logits_reference(
    q_payload, weights, cache, block_table, query_start_loc, row_ends
) -> list[torch.Tensor]:
    """Per row the fp32 logits of its ``row_ends[r]`` keys (a list: the rows differ in length)."""
    q = q_payload.float()
    codes, scales = decode_pages(cache)
    out = []
    bounds = query_start_loc.tolist()
    for b in range(len(bounds) - 1):
        for r in range(bounds[b], bounds[b + 1]):
            n = int(row_ends[r])
            if n == 0:
                out.append(torch.zeros(0, dtype=torch.float32, device=q.device))
                continue
            pgs = block_table[b, : (n + PAGE - 1) // PAGE].long()
            k = codes[pgs].reshape(-1, HEAD_DIM)[:n]
            s = scales[pgs].reshape(-1)[:n]
            dots = torch.einsum("hd,nd->hn", q[r], k)
            logits = (weights[r].float()[:, None] * torch.relu(dots)).sum(0) * s
            out.append(logits)
    return out


def topk_reference(logits: list[torch.Tensor], topk: int = TOPK) -> tuple[torch.Tensor, torch.Tensor]:
    """-> ``indices`` int32 and ``scores`` fp32 ``[rows, topk]``, descending, ties to the lower position."""
    device = logits[0].device if logits else "cpu"
    idx = torch.full((len(logits), topk), -1, dtype=torch.int32, device=device)
    val = torch.full((len(logits), topk), float("-inf"), dtype=torch.float32, device=device)
    for r, x in enumerate(logits):
        k = min(topk, x.numel())
        order = torch.sort(x, descending=True, stable=True).indices[:k]
        idx[r, :k] = order.int()
        val[r, :k] = x[order]
    return idx, val


def check_selection(indices, scores, logits, topk=TOPK, rtol=0.0):
    """Assert the kernel's selection meets the contract against the per-row ``logits`` (see the module doc).

    ``rtol`` 0: ``logits`` are the kernel's own scores (bit-equal scorer) and the selection is an exact top-k. Else
    ``logits`` come from ``logits_reference``: every selected score is within ``rtol`` of its logit (relative to
    ``max(|logit|, 1)``) and no unselected logit exceeds the smallest selected one by more than that.
    """
    for r, x in enumerate(logits):
        n = x.numel()
        k = min(topk, n)
        idx, val = indices[r].long(), scores[r]
        live = idx >= 0
        assert int(live.sum()) == k, (r, int(live.sum()), k)
        sel = idx[live]
        assert (sel.numel() == 0 or int(sel.max()) < n) and len(torch.unique(sel)) == k, r
        assert (idx[~live] == -1).all() and (val[~live] == float("-inf")).all(), r
        if rtol == 0.0:
            assert torch.equal(val[live], x[sel]), r
            want = torch.sort(x, descending=True).values[:k]
            assert torch.equal(torch.sort(val[live], descending=True).values, want), r
            continue
        tol = rtol * x[sel].abs().clamp(min=1.0)
        assert ((val[live] - x[sel]).abs() <= tol).all(), r
        if k < n:
            rest = torch.ones(n, dtype=torch.bool, device=x.device)
            rest[sel] = False
            assert x[rest].max() <= x[sel].min() + rtol * max(float(x[sel].min().abs()), 1.0), r
