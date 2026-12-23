# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``swa_draft_block_bf16kv`` (root README, rule 3): torch only.

Inputs. ``q [reqs * ql, 8 * KV heads, 128]`` bf16: query heads ``8 h .. 8 h + 7`` attend KV head ``h`` only (1 or 2
KV heads per rank); ``kv_cache [pages, KV heads, page, 256]`` bf16, per (KV head, token) 128 K then 128 V values;
``block_table [reqs, max_blocks]``, ``seq_lens [reqs]`` int32, shared by the KV heads. Request r's ``ql`` rows
``r * ql + t`` sit at positions ``p = seq_len - ql + t`` and attend the keys ``p - window < k <= p`` (causal;
non-causal: ``< seq_len``).

Where the kernel rounds: bf16 Q / K / V exact; ``S = Q K^T`` in fp32 MFMAs; ``sm_scale * log2(e)`` folded into one
fp32 FMA with the running max; online softmax in fp32 (exp2); P rounded to bf16 for ``P V``; fp32 accumulation; the
splits' (O, max, sum) combined in split order; the output rounded once to bf16 (RNE).

``decode_reference`` computes the attention in fp64 from the exact values (no bf16 P). Tolerances (``check_close``),
per request and KV head over its rows: cosine >= ``COS_MIN``, relative L2 <= ``REL_L2_MAX`` (the bf16 output alone is
2^-9 per value). The kernel is deterministic for a split count (graph replay included); the split count follows the
request count, so bits can differ between request counts.
"""

import torch

D = 128
HG = 8
COS_MIN = 0.99998
REL_L2_MAX = 4e-3


def decode_reference(q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal=True):
    """fp64 like ``q``; rows of padding requests (``seq_len < ql``) stay NaN."""
    if kv_cache.shape[1] > 1:  # a KV head and its 8 query heads: the one-KV-head problem
        return torch.cat([decode_reference(q[:, h * HG:(h + 1) * HG], kv_cache[:, h:h + 1], block_table, seq_lens, ql,
                                           sm_scale, window, causal) for h in range(kv_cache.shape[1])], dim=1)
    page = kv_cache.shape[2]
    out = torch.full(q.shape, float("nan"), dtype=torch.float64, device=q.device)
    for r, seq in enumerate(seq_lens.tolist()):
        if seq < ql:
            continue
        ctx = seq - ql
        keys = torch.arange(max(0, ctx - window + 1), seq, device=q.device)
        kv = kv_cache[block_table[r][keys // page].long(), 0, keys % page].double()  # [keys, 256]
        k, v = kv[:, :D], kv[:, D:]
        qr = q[r * ql:(r + 1) * ql].double()  # [ql, 8, 128]
        s = torch.einsum("thd,kd->thk", qr, k) * sm_scale
        pos = ctx + torch.arange(ql, device=q.device).view(ql, 1, 1)
        kk = keys.view(1, 1, -1)
        ok = kk > pos - window
        ok = ok & (kk <= pos) if causal else ok
        s = s.masked_fill(~ok, float("-inf"))
        out[r * ql:(r + 1) * ql] = torch.einsum("thk,kd->thd", torch.softmax(s, dim=-1), v)
    return out


def check_close(got, ref, ql):
    """Per request and KV head: cosine and relative L2 of its rows (padding requests skipped). Returns (min cos, max
    rel L2)."""
    if got.shape[1] > HG:
        per = [check_close(got[:, h:h + HG], ref[:, h:h + HG], ql) for h in range(0, got.shape[1], HG)]
        return min(c for c, _ in per), max(e for _, e in per)
    cmin, emax = 1.0, 0.0
    for r in range(got.shape[0] // ql):
        a = got[r * ql:(r + 1) * ql].double().flatten()
        b = ref[r * ql:(r + 1) * ql].flatten()
        if torch.isnan(b).any():
            continue
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        rel = float((a - b).norm() / b.norm())
        cmin, emax = min(cmin, cos), max(emax, rel)
    assert cmin >= COS_MIN and emax <= REL_L2_MAX, (cmin, emax)
    return cmin, emax
