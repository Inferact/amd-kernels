# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``verify_fp8kv`` (root README, rule 3): torch only.

Inputs. ``q [reqs * ql, H, 128]`` bf16 with ``H = 8 * Hkv`` (query head h reads KV head h // 8);
``kv_cache [pages, Hkv, page_size, 256]`` e4m3 bytes, per (token, KV head) 128 K bytes then 128 V bytes;
``block_table [reqs, max_blocks]``, ``seq_lens [reqs]`` int32; per-tensor fp32 ``k_scale`` / ``v_scale``. Request r's
rows ``r ql .. r ql + ql`` are the last ``ql`` positions of its sequence: row t sits at ``p = seq_len - ql + t`` and
attends the keys ``k <= p`` (full causal attention, no window). Requests with ``seq_len < ql`` (CUDA-graph padding)
write nothing.

Where the kernel rounds: K and V widened from e4m3 to bf16 (exact); bf16 Q; ``S = Q K^T`` in fp32 MFMAs,
``k_scale * sm_scale * log2(e)`` folded into the fp32 score scale; online softmax in fp32 (exp2); P rounded to bf16 for
``P V``; fp32 accumulation. Each workgroup's segment leaves its normalized O (rounded to fp16) and log2-sum-exp; the
combine merges a request's segments in workgroup order in fp32, applies ``v_scale`` and rounds to bf16 (RNE).
Deterministic: the same inputs and grid give the same bits (graph replay included).

``verify_reference`` computes the attention in fp64 from the exact K / V values. Tolerances (``check_close``) per
request over its rows: cosine >= ``COS_MIN``, relative L2 <= ``REL_L2_MAX``, elementwise ``atol ATOL, rtol RTOL``.
"""

import torch

D = 128
HG = 8
COS_MIN = 0.99998
REL_L2_MAX = 4e-3
ATOL, RTOL = 8e-3, 1e-2


def verify_reference(q, kv_cache, block_table, seq_lens, ql, sm_scale, k_scale, v_scale):
    """fp64 ``[reqs * ql, H, 128]``; rows of padding requests stay NaN."""
    rows, num_heads, head_dim = q.shape
    assert head_dim == D
    num_kv_heads, page = kv_cache.shape[1], kv_cache.shape[2]
    assert num_heads == HG * num_kv_heads
    cache = kv_cache.view(torch.float8_e4m3fn)
    out = torch.full((rows, num_heads, D), float("nan"), dtype=torch.float64, device=q.device)
    for r, seq in enumerate(seq_lens.tolist()):
        if seq < ql:
            continue
        lo = r * ql
        ctx = seq - ql
        keys = torch.arange(seq, device=q.device)
        kv = cache[block_table[r][keys // page].long(), :, keys % page]
        k = kv[..., :D].double() * k_scale
        v = kv[..., D:].double() * v_scale
        qr = q[lo:lo + ql].double().view(ql, num_kv_heads, HG, D)
        s = torch.einsum("tgjd,kgd->tgjk", qr, k) * sm_scale
        pos = ctx + torch.arange(ql, device=q.device)
        mask = keys[None, :] <= pos[:, None]
        s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
        o = torch.einsum("tgjk,kgd->tgjd", torch.softmax(s, dim=-1), v)
        out[lo:lo + ql] = o.reshape(ql, num_heads, D)
    return out


def check_close(got, ref, name):
    g, r = got.double().flatten(), ref.flatten()
    cos = torch.nn.functional.cosine_similarity(g, r, dim=0).item()
    rel = ((g - r).norm() / r.norm()).item()
    assert cos >= COS_MIN and rel <= REL_L2_MAX, (name, cos, rel)
    torch.testing.assert_close(got.double(), ref, atol=ATOL, rtol=RTOL, msg=name)
    return cos, rel
