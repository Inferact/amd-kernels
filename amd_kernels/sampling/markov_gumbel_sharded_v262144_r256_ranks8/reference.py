# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``markov_gumbel_sharded``: the Markov loop of vLLM's ``DSparkSpeculator._sample_sequential`` for the
Ergo DSpark draft (vocab 262144, Markov rank 256, ``draft_sample_method=probabilistic``, fp32 noise) with the
vocabulary held as 8 shards of 32768 columns, one per rank: each rank computes the bias, the draft logits and the noised
values of its columns only, and the ranks trade one (value, id) per request and step.

For step s = 0..k-1 and request r (``prev`` = the anchor token at s = 0, else the step s-1 draw):
1. ``bias = bf16(sum_j f32(w1[prev, j]) * f32(w2[v, j]))``: fp32 accumulation, one bf16 rounding (the GEMV output).
2. ``y = bf16(f32(base[r, s, v]) + f32(bias[v]))``: one RNE rounding; stored into this rank's draft-logits cache shard
   ``cache[slot, s, v - 32768 rank]`` (before temperature).
3. ``T = temperature[slot]``. T = 0: ``u = y``; else ``u = y / T + noise(v)``, noise = ``-log(-log1p_neg_stable(p))``,
   p = murmur3 uniform of (seed ^ (s << 32), sample_pos - 1 + 2^30, v) (vLLM's ``gumbel.py``, drafting salt).
4. ``draft_tokens[r, s] = argmax_v u`` over the full vocabulary (first id on ties), the same on every rank.

The bias sum order differs from vLLM's GEMM (a bias can differ in its last bf16 bit); everything after it is exact up
to the hardware log. Tests teacher-force ``prev`` with the kernel's own draws and compare ids where the top-2 gap of
the noised values exceeds 0.1 (two bf16 ulps of a logit of magnitude 8).
"""

import torch

V, RANK, WORLD = 262144, 256, 8
VS = V // WORLD
M32 = 0xFFFFFFFF


def _rotl(x, s):
    return ((x << s) | (x >> (32 - s))) & M32


def _mix(h, key):
    key = (key * 0xCC9E2D51) & M32
    key = _rotl(key, 15)
    key = (key * 0x1B873593) & M32
    h = h ^ key
    h = _rotl(h, 13)
    return (h * 5 + 0xE6546B64) & M32


def _fmix(h):
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & M32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def uniform_reference(seed: int, step: int, pos: int, cols: torch.Tensor) -> torch.Tensor:
    s = (seed ^ (step << 32)) & ((1 << 64) - 1)
    h = _mix(_mix(_mix(0, s & M32), (s >> 32) & M32), (pos + (1 << 30)) & M32)
    c = cols.to(torch.int64)
    r = _fmix(_mix(torch.full_like(c, h), c) ^ 16)
    return ((r >> 16).to(torch.float64) * 2.0**-16 + ((r & 0xFFFF).to(torch.float64) + 0.5) * 2.0**-32).float()


def noise_approx(u: torch.Tensor) -> torch.Tensor:
    """-log(-log1p_neg_stable(u)) in fp64 from the fp32 u."""
    u = u.to(torch.float64)
    p = torch.full_like(u, 1.0 / 8.0)
    for k in (7, 6, 5, 4, 3, 2, 1):
        p = 1.0 / k + u * p
    series = -u * p
    direct = torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08))
    l1 = torch.where(u < 0.25, series, direct)
    return (-torch.log(-l1)).to(torch.float32)


def step_reference(base_s, w1, w2, prev, temp, seed, step, pos):
    """One step: (y bf16 [n, V], noised fp32 [n, V]) for ``base_s`` bf16 [n, V] (full vocabulary), per-row ``temp``,
    ``seed`` and draw position ``pos`` (= sample_pos - 1)."""
    bias = (w1[prev].float() @ w2.float().t()).to(torch.bfloat16)
    y = (base_s.float() + bias.float()).to(torch.bfloat16)
    cols = torch.arange(V, device=y.device)
    noised = torch.empty(y.shape, dtype=torch.float32, device=y.device)
    for r in range(y.shape[0]):
        t = float(temp[r])
        yf = y[r].float()
        if t == 0.0:
            noised[r] = yf
        else:
            v = yf if t == 1.0 else yf / t
            noised[r] = v + noise_approx(uniform_reference(int(seed[r]), step, int(pos[r]), cols))
    return y, noised
