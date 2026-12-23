# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch references of this entry's kernels: the contract the tests check.

MXFP4: e2m1 codes packed two per byte along K (low nibble first), one e8m0 scale per 32 K.
The activation quant (``quant.mxfp4_quant``, GEMM1's intermediate quant) uses Quark's even
rule: e8m0 = exponent(amax + half an e2m1 mantissa ulp) - 2, at least 1; values round to the
e2m1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} to nearest, ties to the even code, |v| > 6 saturating
to 6. ``mxfp4_quant_ref`` is bitwise what the kernel writes for an f32 / bf16 input.

``w4a4_moe_ref`` is one MoE call on the dequantized operands in f32: per (token, top-k slot)
gate/up = x @ W13[e]^T, h = SwiGLU(gate, up) = silu(gate) * up quantized by the same rule,
out = sum_k w * (h @ W2[e]^T). The kernels accumulate in f32 in another order and round each
slot to bf16 before the top-k sum, so the tests bound the relative L2 error (< 4e-3) and
check bitwise repeatability separately.

The shared expert is MXFP8 (E4M3 codes, e8m0 ``ceil_pow2(amax / 448)`` per 32) with standard
SwiGLU rounded to bf16 before its intermediate quant; tests compare per-row cosine >= 0.999.
"""

import torch

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741
ROUTED_SCALING = 2.5
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Row-major MXFP4 ([.., K/2] u8, [.., K/32] e8m0 u8) -> f32 [.., K]."""
    lut = torch.cat([_GRID, -_GRID]).to(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], dim=-1).flatten(-2)
    return v * torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)


def mxfp4_quant_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 / bf16 [M, K] -> (codes [M, K/2], e8m0 [M, K/32]), Quark even."""
    m, k = x.shape
    v = x.float().view(m, k // 32, 32)
    amax = v.abs().amax(dim=-1)
    e = ((amax.view(torch.int32) - 0xE00000) >> 23).clamp(min=1)
    a = v.abs() / torch.exp2(e.float() - 127.0).unsqueeze(-1)
    code = torch.zeros_like(a, dtype=torch.uint8)
    for i, mid in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (a >= mid if i % 2 else a > mid).to(torch.uint8)
    code = (code | torch.signbit(v).to(torch.uint8) << 3).view(m, k)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed.contiguous(), e.to(torch.uint8).contiguous()


def swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Standard SwiGLU: silu(g) * u."""
    return torch.nn.functional.silu(g) * u


def w4a4_moe_ref(x_quant, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids) -> torch.Tensor:
    """f32 [M, H] on dequantized operands; weights row-major as stored: w13 [E, 2I, H/2],
    w13_scale [E, 2I, H/32], w2 [E, H, I/2], w2_scale [E, H, I/32]."""
    x = dequant_mxfp4(*x_quant)
    inter = w13.shape[1] // 2
    out = torch.zeros((x.shape[0], w2.shape[1]), device=x.device)
    for e in topk_ids.unique().tolist():
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        gu = x[t] @ dequant_mxfp4(w13[e], w13_scale[e]).t()
        h = dequant_mxfp4(*mxfp4_quant_ref(swiglu(gu[:, :inter], gu[:, inter:])))
        y = h @ dequant_mxfp4(w2[e], w2_scale[e]).t()
        out.index_add_(0, t, y * topk_weights[t, s].float().unsqueeze(1))
    return out


def a16w4_moe_ref(x, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids, *, return_partials=False):
    """BF16 activations x MXFP4 weights: fp32 GEMMs, standard SwiGLU rounded to bf16, one
    bf16 rounding per weighted slot; reduced output sums slots in fp32 then rounds once."""
    m, topk = topk_ids.shape
    inter = w13.shape[1] // 2
    parts = torch.empty((m, topk, w2.shape[1]), device=x.device, dtype=torch.bfloat16)
    for e in topk_ids.unique().tolist():
        t, slot = torch.nonzero(topk_ids == e, as_tuple=True)
        gu = x[t].float() @ dequant_mxfp4(w13[e], w13_scale[e]).t()
        h = swiglu(gu[:, :inter], gu[:, inter:]).bfloat16().float()
        y = h @ dequant_mxfp4(w2[e], w2_scale[e]).t()
        parts[t, slot] = (y * topk_weights[t, slot, None]).bfloat16()
    if return_partials:
        return parts
    return reduce_slots_bf16_ref(parts)


TIE_EPS = 1e-6


def biased_topk_reference(logits, bias, topk, scale):
    """(weights [M, topk], ids [M, topk], sorted choice values [M, topk + 1]) of the biased
    top-k: s = sigmoid(logit), choice = s + bias, weight = s * scale / sum(s over chosen)."""
    s = torch.sigmoid(logits.double())
    choice = s + bias.double()
    vals, ids = torch.topk(choice, topk + 1, dim=-1, sorted=True)
    chosen = torch.gather(s, 1, ids[:, :topk])
    weights = chosen * scale / chosen.sum(-1, keepdim=True)
    return weights, ids[:, :topk], vals


def shared_mxfp8_quant_ref(x):
    """Row-major E4M3 codes and e8m0 ceil_pow2(amax / 448) (exponent >= 1) per 32."""
    v = x.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    u = (v.abs().amax(-1) / 448).contiguous().view(torch.int32)
    e = (u >> 23) & 255
    e = (e + (((u & 0x7FFFFF) != 0) & (e < 255)).int()).clamp(min=1)
    q = (v / torch.exp2(e.float() - 127).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.reshape(x.shape).view(torch.uint8), e.to(torch.uint8)


def dequant_shared_mxfp8(q, s):
    return q.view(torch.float8_e4m3fn).float() * torch.exp2(s.view(torch.uint8).float() - 127).repeat_interleave(32, -1)


def shared_mxfp8_ref(x, w13, s13, w2, s2):
    """Shared expert in fp32 sums (kernels return bf16; tests: per-row cosine >= 0.999)."""
    xq = dequant_shared_mxfp8(*shared_mxfp8_quant_ref(x))
    gu = xq @ dequant_shared_mxfp8(w13, s13).t()
    h = swiglu(gu[:, : gu.shape[1] // 2], gu[:, gu.shape[1] // 2 :]).bfloat16()
    hq = dequant_shared_mxfp8(*shared_mxfp8_quant_ref(h))
    return hq @ dequant_shared_mxfp8(w2, s2).t()


def reduce_slots_bf16_ref(partials, shared=None):
    """BF16 [M, topk, H] (+ shared [M, H]) summed in fp32 slots 0..topk-1, then shared, rounded once."""
    acc = torch.zeros_like(partials[:, 0], dtype=torch.float32)
    for k in range(partials.shape[1]):
        acc = acc + partials[:, k].float()
    if shared is not None:
        acc = acc + shared.float()
    return acc.to(torch.bfloat16)
