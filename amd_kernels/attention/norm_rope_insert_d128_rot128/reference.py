# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of ``kv_norm_rope_insert_multilayer`` (root README, rule 3): torch only.

Per 128-dim K head ``x`` (bf16) of each layer:

1. RMS norm in fp32: 16 groups of 8 consecutive dims, each ``((s0 + s1) + s2) + ... + s7`` of the rounded squares,
   then the tree ((t0 + t1) + (t2 + t3)) + ... over the 16 groups (vLLM's eager ``rms_norm``). ``r = rsqrt(sum / 128
   + eps)`` (the hardware ``v_rsq_f32``, not correctly rounded: here ``torch.rsqrt`` on the tensor's device) and
   ``n = bf16((x * r) * w)`` (fp32 products, one rounding).
2. NeoX RoPE over all 128 dims (halves of 64) on the bf16 ``n``: ``o1 = fma(n1, cos, -(n2 sin))``, ``o2 = fma(n2,
   cos, n1 sin)`` in fp32 (the products of two bf16 are exact), rounded to bf16 once. ``cos_sin_cache [rows, 128]``
   is cos | sin per position; a negative position wraps.
3. Insert into ``[pages, kv_heads, page, 256]`` at ``[slot // page, head, slot % page]``: K (128) then V (128), V as
   given. A slot < 0, or a token at or past the slots given, is skipped.

Tolerance (``check_cache``): ``torch.rsqrt`` may differ from ``v_rsq_f32`` by an ulp, so a normed value may sit one
bf16 ulp from this reference and RoPE can move that ulp into a smaller output; every written value is within one bf16
ulp of the reference or within ``ROW_ATOL`` (2^-6) of its 128-value row's largest magnitude, at least ``EXACT_MIN``
(99.9%) bit-equal, and every cache element the kernel must not write is unchanged. V is bit-exact.
"""

import torch

D = 128
ROT = 128
HALF = ROT // 2
EXACT_MIN = 0.999
ROW_ATOL = 2.0**-6


def _fma32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fp32 ``a * b + c`` with one rounding, for ``a * b`` exact in fp32 (both bf16): the fp64 sum of two fp32 is
    within half an fp32 ulp of the exact sum only up to a double rounding tie, negligible against the tolerance."""
    return (a.double() * b.double() + c.double()).float()


def sum_sq(x: torch.Tensor) -> torch.Tensor:
    """``x [..., 128]`` fp32 -> ``[..., 1]``, step 1's order."""
    sq = (x * x).reshape(*x.shape[:-1], 16, 8)
    t = sq[..., 0]
    for e in range(1, 8):
        t = t + sq[..., e]
    while t.shape[-1] > 1:
        t = t[..., 0::2] + t[..., 1::2]
    return t


def rms_norm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """``x [..., 128]`` bf16, ``w [128]`` bf16 -> bf16 ``n`` (step 1)."""
    x32 = x.float()
    r = torch.rsqrt(sum_sq(x32) * (1.0 / D) + torch.tensor(eps, dtype=torch.float32, device=x.device))
    return ((x32 * r) * w.float()).bfloat16()


def rope_neox(n: torch.Tensor, positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> torch.Tensor:
    """``n [tokens, heads, 128]`` bf16 -> bf16 (step 2)."""
    rows = cos_sin_cache.shape[0]
    pos = torch.where(positions < 0, positions + rows, positions).long()
    cos = cos_sin_cache[pos, :HALF].float()[:, None, :]
    sin = cos_sin_cache[pos, HALF:].float()[:, None, :]
    n = n.float()
    n1, n2 = n[..., :HALF], n[..., HALF:]
    o1 = _fma32(n1, cos, -(n2 * sin))
    o2 = _fma32(n2, cos, n1 * sin)
    return torch.cat([o1, o2], dim=-1).bfloat16()


def insert_reference(cache, k, v, slots):
    """Write ``k``, ``v [n, heads, 128]`` bf16 into a copy of ``cache [pages, heads, page, 256]`` at ``slots [n]``
    (< 0 skipped). Returns (the copy, the mask of the elements written)."""
    out = cache.clone()
    mask = torch.zeros(cache.shape, dtype=torch.bool, device=cache.device)
    page = cache.shape[2]
    keep = slots >= 0
    s = slots[keep].long()
    out[s // page, :, s % page, :D] = k[keep]
    out[s // page, :, s % page, D:] = v[keep]
    mask[s // page, :, s % page] = True
    return out, mask


def kv_norm_rope_insert_multilayer_reference(
    kv, positions, k_norm_weight, cos_sin_cache, kv_caches, slot_mappings, k_scales=None, v_scales=None, eps=1e-6,
    n_insert=None,
):  # fmt: skip
    """``kv [n, layers * 2 * kv_heads * 128]`` (per layer: K heads then V heads) -> per layer (the updated copy of
    its cache, the mask of the elements written); rows >= ``n_insert`` or past the shortest slot mapping are not
    inserted."""
    n = kv.shape[0]
    nl = len(kv_caches)
    nkv = kv_caches[0].shape[1]
    m = min(n if n_insert is None else n_insert, n, *(s.shape[0] for s in slot_mappings))
    x = kv.reshape(n, nl, 2, nkv, D)
    out = []
    for lay in range(nl):
        k = rope_neox(rms_norm_bf16(x[:, lay, 0], k_norm_weight[lay], eps), positions, cos_sin_cache)
        out.append(insert_reference(kv_caches[lay], k[:m], x[:m, lay, 1], slot_mappings[lay][:m]))
    return out


def check_cache(got, ref, before, written, name: str) -> float:
    """bf16 cache pages: near the reference (one ulp, or ROW_ATOL of the 128-element row's largest reference
    magnitude) where written, at least EXACT_MIN of those elements bit-equal, every other element unchanged; returns
    the bit-equal fraction of the written elements."""
    assert torch.equal(got[~written], before[~written]), (name, "an element the kernel must not write changed")
    rows = written.reshape(-1, D).all(-1)
    g, r = got.reshape(-1, D)[rows], ref.reshape(-1, D)[rows]
    gb, rb = g.view(torch.int16).int(), r.view(torch.int16).int()
    step = ((gb ^ rb) & 0x8000 == 0) & ((gb & 0x7FFF) - (rb & 0x7FFF)).abs().le(1)
    row_max = r.float().abs().amax(-1, keepdim=True)
    near = step | ((g.float() - r.float()).abs() <= row_max * ROW_ATOL)
    assert bool(near.all()), (name, int((~near).sum()))
    frac = (gb == rb).float().mean().item() if g.numel() else 1.0
    assert frac >= EXACT_MIN, (name, frac)
    return frac
