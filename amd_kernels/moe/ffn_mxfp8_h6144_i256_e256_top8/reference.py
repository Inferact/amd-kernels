# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of the FFN launch, from row-major checkpoint weights (``ffn_reference``; sums in fp64).

1. Stream: h = bf16(residual + the ranks' summed attention partials), one rounding. The kernel sums in fp32, in rank
   order.
2. Norm: x = bf16(h * rsqrt(mean(h^2) + eps) * post_norm).
3. Router: logits = x @ w_gate^T (fp32 sums in the kernel, 1e-6 relative); s = rcp(1 + exp2(-log2(e) * logit)) in
   fp32; the 8 largest s + bias win; weights = s[ids] * (route_scale / their fp32 sum).
4. Experts: for every pick (t, k) of expert e, x and a are quantized to MXFP8 (e4m3, one e8m0 a 32 columns,
   ceil_pow2(amax / 448), exponent at least 1); g, u = q(x) @ W13[e]^T; a = bf16(silu(g) * u);
   y[t] += weight * (q(a) @ W2[e]^T). The shared expert is one more pick of every token, weight 1.
5. Output: bf16(h + the ranks' summed y), equal on every rank.

Tolerances. Router: ids equal wherever the 8th and 9th choice differ by more than 1e-5, weights to 2e-6 relative.
Experts of one rank: the kernel's stage-1 codes are what a value within the matrix instruction's summation error
quantizes to, and its output is the bf16 of a value within that error given those codes (``tests/.../checks.py``).
Eight ranks: the same on every rank, the output within the ranks' summed errors, and against this reference every
column within 2^-8 |out| + 0.05 rms(y); a row's L2 error depends on which large codes sit on a rounding tie. Repeats, and the
ranks among themselves, are equal bit for bit."""
import torch

E, H, TOPK, RI = 256, 6144, 8, 256
_LOG2E = 1.44269504088896340736


def logits_reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x.double() @ w.double().t()).float()


def sigmoid_reference(logits: torch.Tensor) -> torch.Tensor:
    y = (logits.double() * -_LOG2E).float()
    return 1.0 / (1.0 + torch.exp2(y))


def top8_reference(logits: torch.Tensor, bias: torch.Tensor, routed_scaling_factor: float = 1.0):
    """(weights fp32 [M, 8], ids int32 [M, 8]) from fp32 logits [M, 256] and the fp32 correction bias [256]."""
    sig = sigmoid_reference(logits)
    ids = torch.sort(sig + bias, dim=-1, descending=True, stable=True)[1][:, :TOPK]
    picked = sig.gather(1, ids)
    total = picked[:, 0].clone()
    for k in range(1, TOPK):
        total = total + picked[:, k]
    scale = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=logits.device)
    return picked * (scale / total)[:, None], ids.to(torch.int32)


def top8_margin(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The gap between each row's 8th and 9th largest choice (where an id may legitimately differ when it is tiny)."""
    v = torch.topk(sigmoid_reference(logits) + bias, TOPK + 1, dim=-1, sorted=True)[0]
    return v[:, TOPK - 1] - v[:, TOPK]


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, K] -> e4m3 codes [M, K] (uint8 view) and e8m0 [M, K / 32] (the exponent of ceil_pow2(amax / 448),
    at least 1)."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, k)
    return codes.to(torch.float8_e4m3fn).view(torch.uint8), e.to(torch.uint8)


def dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp64 values of e4m3 codes [N, K] (any 1-byte type) with e8m0 [N, K / 32]."""
    v = codes.view(torch.float8_e4m3fn).double().view(codes.shape[0], -1, 32)
    return (v * torch.exp2(scales.view(torch.uint8).double() - 127).unsqueeze(-1)).view(codes.shape)


def experts_reference(x, ids, weights, w13, w13s, w2, w2s) -> torch.Tensor:
    """fp64 [M, H]; ``w13`` [E, 2 I, H], ``w2`` [E, H, I] e4m3 row-major, their e8m0 [.., K / 32]."""
    q = dequant(*quantize_mxfp8(x))
    out = torch.zeros(x.shape[0], H, dtype=torch.float64, device=x.device)
    for e in ids.unique().tolist():
        rows, slot = torch.nonzero(ids == e, as_tuple=True)
        gu = q[rows] @ dequant(w13[e], w13s[e]).t()
        g, u = gu[:, :RI], gu[:, RI:]
        h = dequant(*quantize_mxfp8((torch.sigmoid(g) * g * u).float().bfloat16()))
        out.index_add_(0, rows, (h @ dequant(w2[e], w2s[e]).t()) * weights[rows, slot].double()[:, None])
    return out


def stream_reference(attn_partials, residual) -> torch.Tensor:
    """bf16 [M, H]: the residual plus every rank's attention partial."""
    return (residual.double() + sum(p.double() for p in attn_partials)).float().bfloat16()


def rms_norm_reference(h, post_norm, eps: float = 1e-5) -> torch.Tensor:
    v = h.double()
    return (v * (v.square().mean(1, keepdim=True) + eps).rsqrt() * post_norm.double()).float().bfloat16()


def moe_reference(x, w_gate, bias, experts, shared, route_scale: float = 2.5) -> torch.Tensor:
    """One rank's partial, fp64 [M, H]; ``experts`` (w13, w13s, w2, w2s) and ``shared`` (the same four of one expert)
    row-major."""
    weights, ids = top8_reference(logits_reference(x, w_gate), bias, route_scale)
    one = torch.zeros(len(x), 1, dtype=torch.int32, device=x.device)
    return experts_reference(x, ids, weights, *experts) + experts_reference(x, one, one + 1.0, *[t[None] for t in shared])


def ffn_reference(attn_partials, residual, post_norm, w_gate, bias, ranks, route_scale: float = 2.5, eps: float = 1e-5):
    """bf16 [M, H] of all ranks' partials and weights (``ranks``: (experts, shared) a rank)."""
    h = stream_reference(attn_partials, residual)
    x = rms_norm_reference(h, post_norm, eps)
    y = sum(moe_reference(x, w_gate, bias, e, s, route_scale) for e, s in ranks)
    return (h.double() + y).float().bfloat16()
