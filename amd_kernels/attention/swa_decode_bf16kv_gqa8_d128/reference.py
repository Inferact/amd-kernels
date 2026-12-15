# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``swa_decode_bf16kv`` (root README, rule 3): torch only.

Inputs. ``q [rows, H, 128]`` bf16 with ``H = 8 * Hkv`` (query head h reads KV head h // 8); ``kv_cache [pages, Hkv,
page_size, 256]`` bf16, per (token, KV head) 128 K values then 128 V values (vLLM's packed layout);
``block_table [reqs, max_blocks]``, ``seq_lens [reqs]``, ``query_start_loc [reqs + 1]`` int32. Request r's rows
``query_start_loc[r] .. query_start_loc[r + 1]`` (at most 9) are the last positions of its sequence: row t sits at
position ``p = seq_len - rows_r + t`` and attends the keys ``p - window < k <= p`` (non-causal: ``k < seq_len``).
Requests with ``seq_len < rows_r`` (graph padding) are not written.

Where the kernel rounds: bf16 Q and K into fp32 MFMA scores; ``sm_scale * log2(e)`` folded into the fp32 score
scale; online softmax in fp32 (exp2); P rounded to bf16 for ``P V``; fp32 accumulation; one division by the sum at
the end; the output rounded to bf16 (RNE). With splits > 1 the partial (O, max, sum) rows are combined in split
order (deterministic; the split count follows the request count).

``decode_reference`` computes the same attention in fp64 (no bf16 rounding of P). Tolerances (``check_close``) per
(request, KV head): cosine >= ``COS_MIN``, relative L2 <= ``REL_L2_MAX``, elementwise ``atol ATOL, rtol RTOL``.
Measured on the tests' cases (MI355X): cosine >= 0.999998, relative L2 <= 2.0e-3 (the bf16 output alone is
2^-9 = 2.0e-3 per value). Two runs give the same bits.
"""

import torch

D = 128
HG = 8  # query heads per KV head
TOK = 2 * D

COS_MIN = 0.99998
REL_L2_MAX = 4e-3
ATOL, RTOL = 8e-3, 1e-2


def decode_reference(q, kv_cache, block_table, seq_lens, query_start_loc, sm_scale, window, causal):
    """fp64 ``[rows, H, 128]``; rows of no request (or of a request without keys) stay NaN."""
    rows, num_heads, head_dim = q.shape
    assert head_dim == D
    num_kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    assert num_heads == HG * num_kv_heads
    out = torch.full((rows, num_heads, D), float("nan"), dtype=torch.float64, device=q.device)
    starts = query_start_loc.tolist()
    for r, seq in enumerate(seq_lens.tolist()):
        lo, hi = starts[r], starts[r + 1]
        ql = hi - lo
        if ql <= 0 or seq < ql:
            continue
        ctx = seq - ql
        keys = torch.arange(max(0, ctx - window + 1), seq, device=q.device)
        kv = kv_cache[block_table[r][keys // page].long(), :, keys % page].double()  # [keys, Hkv, 256]
        k, v = kv[..., :D], kv[..., D:]
        qr = q[lo:hi].double().view(ql, num_kv_heads, HG, D)
        s = torch.einsum("tgjd,kgd->tgjk", qr, k) * sm_scale
        pos = ctx + torch.arange(ql, device=q.device)
        mask = keys[None, :] > pos[:, None] - window
        if causal:
            mask &= keys[None, :] <= pos[:, None]
        s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
        o = torch.einsum("tgjk,kgd->tgjd", torch.softmax(s, dim=-1), v)
        out[lo:hi] = o.reshape(ql, num_heads, D)
    return out


def check_close(got: torch.Tensor, ref: torch.Tensor, name: str) -> tuple[float, float]:
    """``got`` / ``ref`` ``[rows, 8, 128]`` of one (request, KV head): the tolerances above. Returns (cosine,
    relative L2)."""
    g, r = got.double().flatten(), ref.flatten()
    cos = torch.nn.functional.cosine_similarity(g, r, dim=0).item()
    rel = ((g - r).norm() / r.norm()).item()
    assert cos >= COS_MIN and rel <= REL_L2_MAX, (name, cos, rel)
    torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL, msg=name)
    return cos, rel
