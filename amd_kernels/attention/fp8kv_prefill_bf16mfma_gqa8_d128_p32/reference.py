# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference of the paged FP8-KV prefill attention with bf16 queries (the contract of ``fp8kv_prefill``).

Inputs: bf16 queries ``q [T, 8, 128]`` (packed sequences), the layer's paged cache ``[pages, 1, 32, 256]`` holding per
token K (bytes 0-127) and V (128-255) in e4m3 with per-tensor ``k_descale`` / ``v_descale``, block tables,
per-sequence KV lengths and packed query offsets. Query ``i`` of a sequence with ``n`` new tokens and KV length ``L``
sits at position ``L - n + i`` and attends keys ``0 .. L - n + i`` (the cached prefix and the causal new block). With
``k_new`` / ``v_new`` (the new tokens' bf16 K/V, packed like q) the new block's keys and values are those bf16 values and
only the prefix ``0 .. L - n - 1`` comes from the cache; without them the new tokens' K/V are read back from the cache.

Reference numerics: fp64 throughout on the bf16 queries, the dequantized K, V (e4m3 * descale) and the bf16 new K/V;
output rounded to bf16. The kernel converts e4m3 -> bf16 exactly (the bf16 new K/V enter the MFMAs as they are),
multiplies bf16 Q x bf16 K and bf16 P x bf16 V on MFMAs with fp32 accumulation, applies ``softmax_scale * k_descale``
to the fp32 logits of cached keys (``softmax_scale`` to those of new keys) and ``v_descale`` to the fp32 output of cached
values, and keeps the online softmax in fp32 (exp2) against a fixed reference: the max of a row's scores in the first
tile of its split. A tile where 16 weights of a row sum to more than 2^8 is redone with the running max as the new
reference. With ``k_norm`` this check is skipped wherever no weight can leave fp32's range; the reference may then lie a
whole number of log2 units above the first tile's max. P is rounded to bf16 (the row sum is the fp32 sum of the rounded
P). The key at the reference has an exact weight; a dominant weight from a later tile is rounded like all others,
without ``k_norm`` only while it stays below 2^8, with it always. With split-K the normalized partials are stored in
fp16 before an fp32 combine. Tolerance (tests): relative L2 <= ``REL_L2_TOL`` and cosine >= ``COS_MIN`` per sequence
against this reference; two runs match bit for bit.
"""

import torch

REL_L2_TOL = 0.006
COS_MIN = 0.99998
H, D, PAGE = 8, 128, 32


def gather_kv(kv_cache, block_row, kv_len):
    """Contiguous fp64 ``[kv_len, 128]`` K and V of one sequence (e4m3 codes, not yet descaled)."""
    pages = -(-kv_len // PAGE)
    rows = kv_cache[block_row[:pages].long(), 0].reshape(pages * PAGE, 2 * D)[:kv_len]
    rows = rows.view(torch.float8_e4m3fn).double()
    return rows[:, :D], rows[:, D:]


def fp8kv_prefill_reference(q, kv_cache, block_table, cu_seqlens_q, seq_lens, k_descale, v_descale, softmax_scale,
                            chunk=256, rows=None, k_new=None, v_new=None):
    """fp64 attention per the module docstring; returns ``[T, 8, 128]`` bf16. ``rows``: per sequence, the local query
    ranges to compute (others stay zero; for long sequences)."""
    out = torch.zeros(q.shape, dtype=torch.bfloat16, device=q.device)
    cu = cu_seqlens_q.tolist()
    lens = seq_lens.tolist()
    kd_, vd_ = float(k_descale), float(v_descale)
    for b in range(len(lens)):
        s0, s1, L = cu[b], cu[b + 1], lens[b]
        n = s1 - s0
        if n == 0:
            continue
        k, v = gather_kv(kv_cache, block_table[b], L)
        k = k * kd_
        v = v * vd_
        if k_new is not None:
            k[L - n:] = k_new[s0:s1, 0].double()
            v[L - n:] = v_new[s0:s1, 0].double()
        spans = [(0, n)] if rows is None else rows[b]
        for c0, c1 in ((a, min(e, a + chunk)) for s_, e in spans for a in range(s_, e, chunk)):
            qq = q[s0 + c0:s0 + c1].double()
            hi = L - n + c1
            sc = torch.einsum("thd,kd->thk", qq, k[:hi]) * softmax_scale
            pos = L - n + torch.arange(c0, c1, device=q.device)
            mask = torch.arange(hi, device=q.device)[None, :] > pos[:, None]
            sc.masked_fill_(mask[:, None, :], float("-inf"))
            out[s0 + c0:s0 + c1] = torch.einsum("thk,kd->thd", sc.softmax(-1), v[:hi]).to(torch.bfloat16)
    return out
