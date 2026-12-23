# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch references of the MXFP8 routed MoE contract."""

import torch

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741


def mxfp8_quant_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 / bf16 [M, K] -> (e4m3 codes u8 [M, K], e8m0 u8 [M, K/32]), ceil_pow2(amax/448)."""
    v = x.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    u = (v.abs().amax(-1) / 448).contiguous().view(torch.int32)
    e = (u >> 23) & 255
    e = (e + (((u & 0x7FFFFF) != 0) & (e < 255)).int()).clamp(min=1)
    q = (v / torch.exp2(e.float() - 127.0).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.reshape(x.shape).view(torch.uint8), e.to(torch.uint8)


def dequant_mxfp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.view(torch.float8_e4m3fn).float() * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)


def swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(g) * u


def w8a8_moe_ref(x, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids) -> torch.Tensor:
    """fp32 on dequantized mxp8 operands; row-major weights [E, N, K] and scales [E, N, K/32]."""
    xq, xs = mxfp8_quant_ref(x)
    xd = dequant_mxfp8(xq, xs)
    inter = w13.shape[1] // 2
    out = torch.zeros((x.shape[0], w2.shape[1]), device=x.device)
    for e in topk_ids.unique().tolist():
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        gu = xd[t] @ dequant_mxfp8(w13[e], w13_scale[e]).t()
        h = swiglu(gu[:, :inter], gu[:, inter:])
        hq, hs = mxfp8_quant_ref(h)
        y = dequant_mxfp8(hq, hs) @ dequant_mxfp8(w2[e], w2_scale[e]).t()
        out.index_add_(0, t, y * topk_weights[t, s].float().unsqueeze(1))
    return out


def shared_mxfp8_ref(x, w13, s13, w2, s2):
    """Shared expert in fp32 sums (kernels return bf16; tests: per-row cosine >= 0.999)."""
    xq = dequant_mxfp8(*mxfp8_quant_ref(x))
    gu = xq @ dequant_mxfp8(w13, s13).t()
    h = swiglu(gu[:, : gu.shape[1] // 2], gu[:, gu.shape[1] // 2 :]).bfloat16()
    hq = dequant_mxfp8(*mxfp8_quant_ref(h))
    return hq @ dequant_mxfp8(w2, s2).t()


def reduce_slots_bf16_ref(partials, shared=None):
    acc = torch.zeros_like(partials[:, 0], dtype=torch.float32)
    for k in range(partials.shape[1]):
        acc = acc + partials[:, k].float()
    if shared is not None:
        acc = acc + shared.float()
    return acc.to(torch.bfloat16)


def biased_topk_reference(logits, bias, topk, scale):
    s = torch.sigmoid(logits.double())
    choice = s + bias.double()
    vals, ids = torch.topk(choice, topk + 1, dim=-1, sorted=True)
    chosen = torch.gather(s, 1, ids[:, :topk])
    weights = chosen * scale / chosen.sum(-1, keepdim=True)
    return weights, ids[:, :topk], vals
