# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of the attention prologue (TP8 shard: 8 q heads, 1 KV head, head dim 128, hidden 8192).

1. qkv = x [M, 8192] @ W^T [1280, 8192]: the bf16 operands' product in fp64, rounded once to bf16 (the kernel sums in
   fp32, K ascending within a split, splits in order; it differs only in the sum order, which flips the rounding of
   rare elements by one bf16 ulp).
2. q heads 0-7 and the k head: fp32 x = qkv, y = (x * rsqrt(mean(x^2) + eps)) * w (w fp32 [128]); sliding layers then
   apply interleaved RoPE on pairs (2i, 2i + 1) with fp32 cos / sin = cos_sin_cache[pos, i], cos_sin_cache[pos, 64 + i]:
   (a cos - b sin, b cos + a sin); one bf16 rounding. v is the GEMM output unchanged. This is vLLM's
   ``fused_qk_norm_rope`` (non-NeoX) on the bf16 GEMM output.
3. The K / V insert of rows with slot >= 0 (rows >= len(slots) are not inserted): token slot % block_size of block
   slot // block_size; sliding: the bf16 values; global: e4m3fn of fp32(bf16 value) / scale, RNE, saturated at +-448
   (vLLM's ``reshape_and_cache_flash`` with kv_cache_dtype "fp8").

Tolerance in the tests: q / k / v within one bf16 ulp of the reference plus 1e-5 of the row maximum on at least 99.9%
of the elements, per-head cosine >= 0.99999; cache bytes: the same, e4m3 codes within one step; bytes outside the
written slots unchanged; two runs bit for bit equal.
"""
import torch

D, NQ = 128, 8


def qkv_norm_rope_insert_reference(x, w, positions, slots, cos_sin_cache, q_weight, k_weight, eps, k_cache, v_cache,
                                   k_scale, v_scale, sliding: bool):
    """Returns qkv [M, 1280] bf16 and writes ``k_cache`` / ``v_cache`` ([blocks, block_size, 1, 128] views)."""
    m = x.shape[0]
    qkv = (x.double() @ w.double().t()).bfloat16()
    h = qkv.float().view(m, NQ + 2, D)
    nh = h[:, :NQ + 1]
    wt = torch.cat([q_weight.float().expand(NQ, D), k_weight.float().view(1, D)], 0)
    y = nh * torch.rsqrt(nh.pow(2).mean(-1, keepdim=True) + eps) * wt
    if sliding:
        cs = cos_sin_cache[positions.long()].float()
        c, s = cs[:, None, :D // 2], cs[:, None, D // 2:]
        a, b = y[..., 0::2], y[..., 1::2]
        y = torch.stack([a * c - b * s, b * c + a * s], -1).view(m, NQ + 1, D)
    out = torch.cat([y.bfloat16().view(m, -1), qkv[:, (NQ + 1) * D:]], 1)
    n = min(m, slots.numel())
    sl = slots[:n].long()
    ok = sl >= 0
    rows = torch.arange(n, device=x.device)[ok]
    sl = sl[ok]
    bs = k_cache.shape[1]
    kv = out[rows, NQ * D:].view(-1, 2, D)
    for cache, val, scale in ((k_cache, kv[:, 0], k_scale), (v_cache, kv[:, 1], v_scale)):
        if cache.dtype == torch.bfloat16:
            cache[sl // bs, sl % bs, 0] = val
        else:
            q = (val.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            cache[sl // bs, sl % bs, 0] = q.view(cache.dtype)
    return out
