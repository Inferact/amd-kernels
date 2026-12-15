# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference of the paged FP8-KV prefill attention (the contract of ``fp8kv_prefill``).

Inputs: e4m3 queries ``q [T, 8, 128]`` (the caller quantizes bf16 queries with a per-tensor scale, ``q_descale``),
the layer's paged cache ``[pages, 1, 32, 256]`` holding per token K (bytes 0-127) and V (128-255) in e4m3 with
per-tensor ``k_descale`` / ``v_descale``, block tables, per-sequence KV lengths and packed query offsets.
Query ``i`` of a sequence with ``n`` new tokens and KV length ``L`` sits at position ``L - n + i`` and attends keys
``0 .. L - n + i`` (the cached prefix and the causal new block: the new tokens' K/V are already in the cache).

Reference numerics: dequantized fp32 Q, K, V; fp32 scores times ``softmax_scale``; fp32 softmax; fp32 P @ V; bf16
output. The kernel differs in where it rounds: P is rounded to e4m3 per 64-key tile (scaled by up to 2^4.8 below
e4m3's maximum before rounding, the row sum taken before rounding) and the PV / QK products accumulate in fp32 by
MFMA order; split-K partials are stored in bf16 before the fp32 combine. Tolerance (tests): cosine >= ``COS_MIN``
and relative L2 <= ``REL_L2_TOL`` against this reference per sequence; two runs match bit for bit.
"""

import torch

COS_MIN = 0.999
REL_L2_TOL = 0.03
H, D, PAGE = 8, 128, 32


def gather_kv(kv_cache, block_row, kv_len):
    """Contiguous fp32 ``[kv_len, 128]`` K and V of one sequence (e4m3 codes, not yet descaled)."""
    pages = -(-kv_len // PAGE)
    rows = kv_cache[block_row[:pages].long(), 0].reshape(pages * PAGE, 2 * D)[:kv_len]
    rows = rows.view(torch.float8_e4m3fn).float()
    return rows[:, :D], rows[:, D:]


def fp8kv_prefill_reference(q, kv_cache, block_table, cu_seqlens_q, seq_lens, q_descale, k_descale, v_descale,
                            softmax_scale, chunk=512, rows=None):
    """fp32 attention per the module docstring; returns ``[T, 8, 128]`` bf16. ``rows``: per sequence, the local query
    ranges to compute (others stay zero; for long sequences)."""
    out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
    cu = cu_seqlens_q.tolist()
    lens = seq_lens.tolist()
    qd, kd_, vd_ = float(q_descale), float(k_descale), float(v_descale)
    for b in range(len(lens)):
        s0, s1, L = cu[b], cu[b + 1], lens[b]
        n = s1 - s0
        if n == 0:
            continue
        k, v = gather_kv(kv_cache, block_table[b], L)
        k = k * kd_
        v = v * vd_
        spans = [(0, n)] if rows is None else rows[b]
        for c0, c1 in ((a, min(e, a + chunk)) for s_, e in spans for a in range(s_, e, chunk)):
            qq = q[s0 + c0:s0 + c1].float() * qd
            hi = L - n + c1
            sc = torch.einsum("thd,kd->thk", qq, k[:hi]) * softmax_scale
            pos = L - n + torch.arange(c0, c1, device=q.device)
            mask = torch.arange(hi, device=q.device)[None, :] > pos[:, None]
            sc.masked_fill_(mask[:, None, :], float("-inf"))
            out[s0 + c0:s0 + c1] = torch.einsum("thk,kd->thd", sc.softmax(-1), v[:hi]).to(torch.bfloat16)
    return out
