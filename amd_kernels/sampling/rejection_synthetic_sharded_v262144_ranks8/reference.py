# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``rejection_sample_sharded``: vLLM's ``rejection_sample`` for ``rejection_sample_method=synthetic``
(replicated bf16 draft-logits cache, no watermark, block verification or FLy window) over a vocabulary of 262144 held
as 8 shards of 32768 columns, one per rank, as the TP8 lm_head writes them; every rank returns the same tokens.

Inputs per rank: ``logits`` bf16 [M, 32768], this rank's vocabulary shard (columns [32768 rank, 32768 (rank + 1)))
of the raw lm_head output (no temperature, no mask); ``draft_logits`` bf16 [R, S, Vd] with Vd = 262144 (the
replicated Markov-sampler cache, pre-temperature) or Vd = 32768 (a cache that holds only this rank's columns);
``draft_sampled`` int64 [M] (row i + 1 of a request is the draft token of row i, < 0: a placeholder, always rejected),
``pos`` int64 [M], ``cu_num_logits`` int32 [B + 1] (request b owns rows [cu[b], cu[b + 1]), at most S + 1 of them),
``idx_mapping`` int32 [B] (request state), ``temperature`` / ``draft_temperature`` fp32 [R], ``seed`` int64 [R],
``rates`` fp32 [S] (conditional acceptance rates).

Per request with n = cu[b + 1] - cu[b] rows, step j = 0 .. n - 2 in order:
1. ``u = max(philox(seed, pos[cu[b] + j]), 2^-31)``: Triton's ``tl.rand`` (Philox 4x32-10).
2. accept iff the draft token of step j is >= 0 and ``u < rates[j]``; stop at the first rejection (``acc`` = the
   accepted count).
3. Row ``cu[b] + acc`` gets one token. Temperature 0: the lowest-id argmax of the target row. Otherwise the argmax of
   ``residual + gumbel``: ``residual`` is the target row / T for the bonus row (acc = n - 1) or a placeholder draft,
   else ``log p + log1p_neg_stable(q / p)`` where ``q < p`` and -inf elsewhere, with ``log p = t / T - lse(t / T)``,
   ``log q = d / Td - lse(d / Td)`` over the full vocabulary (d = draft row (slot, acc)); ``gumbel =
   -log(-log1p_neg_stable(u'))`` with u' the fp32 murmur3 uniform of (seed, pos[cu[b] + acc], vocab id). Ties take
   the lowest id; a row with no finite value takes id 0.
Output (identical on every rank): ``sampled`` int64 [B, S + 1] (the accepted draft tokens, the resampled token at
``acc``, -1 after) and ``num_sampled`` int32 [B] = ``acc + 1``.

The reference works in fp64 over the full bf16 rows; the kernel's fp32 sums, exp and log differ in the last bits, so
an argmax can differ only where its top-2 gap is tiny: ``margin`` fp32 [B] is that gap (the acceptance test is
exact: the kernel's Philox draw is bit-exact), and tests compare tokens where it exceeds 1e-3.
"""
import numpy as np
import torch

V = 262144
WORLD = 8
VS = V // WORLD
U_MIN = 4.6566127342e-10
_M32 = 0xFFFFFFFF
_M64 = (1 << 64) - 1


def philox_uniform(seed: int, pos: int) -> float:
    """Triton's ``tl.rand(seed, pos)`` as an fp32 value, clamped to the smallest positive output."""
    k0, k1 = seed & _M32, (seed >> 32) & _M32
    c0, c1, c2, c3 = pos & _M32, (pos >> 32) & _M32, 0, 0
    for _ in range(10):
        a, b = c0, c2
        c0 = (((0xCD9E8D57 * b) >> 32) ^ c1 ^ k0) & _M32
        c2 = (((0xD2511F53 * a) >> 32) ^ c3 ^ k1) & _M32
        c1 = (0xCD9E8D57 * b) & _M32
        c3 = (0xD2511F53 * a) & _M32
        k0 = (k0 + 0x9E3779B9) & _M32
        k1 = (k1 + 0xBB67AE85) & _M32
    x = c0 - (1 << 32) if c0 >= (1 << 31) else c0
    x = -x - 1 if x < 0 else x
    return max(float(np.float32(x) * np.float32(U_MIN)), U_MIN)


def _rotl(x, s):
    return ((x << s) | (x >> (32 - s))) & _M32


def _mix(h, key):
    key = (key * 0xCC9E2D51) & _M32
    key = _rotl(key, 15)
    key = (key * 0x1B873593) & _M32
    return (_rotl(h ^ key, 13) * 5 + 0xE6546B64) & _M32


def gumbel_noise(seed: int, pos: int, cols: torch.Tensor) -> torch.Tensor:
    """fp64 ``-log(-log1p_neg_stable(u))`` of the fp32 murmur3 uniform of (seed, pos, column)."""
    h = _mix(_mix(_mix(0, seed & _M32), (seed >> 32) & _M32), pos & _M32)
    c = cols.to(torch.int64)
    key = (c * 0xCC9E2D51) & _M32
    key = ((key << 15) | (key >> 17)) & _M32
    key = (key * 0x1B873593) & _M32
    x = torch.full_like(c, h) ^ key
    x = ((x << 13) | (x >> 19)) & _M32
    x = ((x * 5 + 0xE6546B64) & _M32) ^ 16
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & _M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & _M32
    r = x ^ (x >> 16)
    u = ((r >> 16).double() * 2.0**-16 + ((r & 0xFFFF).double() + 0.5) * 2.0**-32).float().double()
    p = torch.full_like(u, 1.0 / 8.0)
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = 1.0 / k + u * p
    l1 = torch.where(u < 0.25, -u * p, torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08)))
    return -torch.log(-l1)


def _log1p_neg_stable(v: torch.Tensor) -> torch.Tensor:
    p = torch.full_like(v, 1.0 / 8.0)
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = 1.0 / k + v * p
    return torch.where(v < 0.25, -v * p, torch.log(torch.clamp(1.0 - v, min=5.960464477539063e-08)))


def _argmax_lowest(x: torch.Tensor) -> int:
    """The lowest index of the maximum (torch.argmax does not promise it)."""
    return int((x == x.max()).nonzero()[0])


def _top_gap(x: torch.Tensor) -> float:
    t = x.topk(2).values
    return float(t[0] - t[1])


def rejection_sample_sharded_reference(logits, draft_logits, draft_sampled, pos, cu_num_logits, idx_mapping,
                                       temperature, draft_temperature, seed, rates):
    """(sampled int64 [B, S + 1], num_sampled int32 [B], margin fp32 [B]) of the module's contract; ``logits`` is the
    full bf16 [M, 262144] (the 8 shards side by side), ``draft_logits`` the full-vocabulary cache."""
    b = idx_mapping.shape[0]
    s = draft_logits.shape[1]
    assert logits.shape[1] == V and draft_logits.shape[2] == V
    dev = logits.device
    sampled = torch.full((b, s + 1), -1, dtype=torch.int64)
    num_sampled = torch.zeros(b, dtype=torch.int32)
    margin = torch.full((b,), float("inf"), dtype=torch.float32)
    ds, ps, cu = draft_sampled.cpu().tolist(), pos.cpu().tolist(), cu_num_logits.cpu().tolist()
    cols = torch.arange(V, device=dev)
    for r in range(b):
        slot = int(idx_mapping[r])
        temp, dtemp = float(temperature[slot]), float(draft_temperature[slot])
        sd = int(seed[slot]) & _M64
        base, n = cu[r], cu[r + 1] - cu[r]
        acc = 0
        for j in range(n - 1):
            u = philox_uniform(sd, ps[base + j])
            if not (ds[base + j + 1] >= 0 and u < float(rates[j])):
                break
            acc += 1
        t = logits[base + acc].double()
        if temp != 0.0:
            t = (logits[base + acc].float() / torch.tensor(temp, dtype=torch.float32, device=dev)).double()
        bonus = acc == n - 1
        tok = -1 if bonus else ds[base + acc + 1]
        if temp == 0.0:
            token = _argmax_lowest(t)
            margin[r] = _top_gap(t)
        else:
            if bonus or tok < 0:
                res = t
            else:
                lp_t = t - torch.logsumexp(t, 0)
                d = draft_logits[slot, acc].double() / float(np.float32(dtemp))
                lp_d = d - torch.logsumexp(d, 0)
                ratio = torch.exp(lp_d - lp_t)
                res = torch.where(ratio < 1.0, lp_t + _log1p_neg_stable(ratio), torch.full_like(t, float("-inf")))
            val = res + gumbel_noise(sd, ps[base + acc], cols)
            token = _argmax_lowest(val) if torch.isfinite(val.max()) else 0
            margin[r] = _top_gap(val) if torch.isfinite(val.max()) else float("inf")
        sampled[r, :acc] = torch.tensor(ds[base + 1:base + 1 + acc], dtype=torch.int64)
        sampled[r, acc] = token
        num_sampled[r] = acc + 1
    return sampled, num_sampled, margin
