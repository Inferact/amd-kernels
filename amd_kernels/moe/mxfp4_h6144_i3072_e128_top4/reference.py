# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference for the W4A4 (MXFP4) MoE prefill chain: the contract every kernel
meets. Shape: hidden H = 6144, intermediate I = 3072, E = 128 routed experts, top-4,
all on one GPU; the shared expert is a separate MXFP8 MLP (2I = 6144 gate/up rows).

Formats (matching ROCm/aiter's ``shuffle_weight (16, 16)`` and ``e8m0_shuffle`` layouts,
https://github.com/ROCm/aiter, ``aiter/ops/shuffle.py`` and ``aiter/utility/fp4_utils.py``):

- MXFP4: e2m1 codes, two per byte, low nibble first, magnitudes {0, 0.5, 1, 1.5,
  2, 3, 4, 6} and the sign in bit 3; one E8M0 byte per 32 values along K. The
  scale is Quark's ``even`` rule (the checkpoint's ``scale_calculation_mode``):
  ``byte = max(((bits(amax) + 0x200000) >> 23) - 2, 1)`` (carry at mantissa 1.75,
  never 0); values are divided by ``2^(byte - 127)``, clamped to 6 and rounded to
  the nearest e2m1 magnitude, ties to the even code (``quantize_mxfp4``).
- MXFP8: E4M3 codes rounded to nearest even, one E8M0 byte per 32 values,
  ``ceil(log2(amax / 448)) + 127`` (``quantize_mxfp8``). Scale tensors that a GEMM
  reads are in ROCm/aiter's ``e8m0_shuffle`` layout (``unshuffle_scales`` undoes it).
- Routed weights: W13 ``[E, 2I, H/2]`` (gate rows then up rows) and W2
  ``[E, H, I/2]`` MXFP4 codes, ROCm/aiter ``shuffle_weight (16, 16)``, with
  ``e8m0_shuffle`` scales.

Where the chain rounds (all products accumulate in FP32):

1. Routed experts (``moe_reference``): the MXFP4 activation, ``h =
   swiglu_oai(x @ W13^T)`` from FP32 accumulators, MXFP4 ``h`` (Quark even from FP32
   ``h``, no BF16 rounding), ``h @ W2^T`` times the routing weight in FP32, one BF16
   partial row per (token, slot), summed in FP32 in slot order and rounded to BF16.
   The emulated reference meets cosine ``COS_MIN`` and rel. L2 ``REL_L2_MAX``; the
   FP32 target (no activation / intermediate quantization) bounds the format's own
   error, ``REL_L2_MAX_FP32``. gemm1 / gemm2 alone: ``GEMM1_COS_MIN`` /
   ``GEMM2_COS_MIN``.
2. Shared expert gate/up (``shared_gateup_reference``): MXFP8 x MXFP8, SwiGLU-OAI on
   the FP32 accumulators, BF16 ``h``, MXFP8 codes: per-row cosine
   ``SHARED_COS_MIN``.

SwiGLU-OAI: ``g = min(gate, 7)``, ``u = clamp(up, -7, 7)``, ``g * sigmoid(1.702 g) *
(u + 1)``. Cosine ~1 and deterministic, not bitwise (root README, rule 3).
"""

import torch

H, I, E, TOPK = 6144, 3072, 128, 4  # noqa: E741
BLOCK = 32
E4M3_MAX = 448.0
SWIGLU_ALPHA = 1.702
SWIGLU_BETA = 1.0
SWIGLU_LIMIT = 7.0
ROUTED_SCALING = 2.0

# Measured tolerances across the covered TP1 MoE shapes (MI355X)
GEMM1_COS_MIN = 0.999
GEMM1_ROW_COS_MIN = 0.97
GEMM2_COS_MIN = 0.9999
SHARED_COS_MIN = 0.999
COS_MIN = 0.9999
REL_L2_MAX = 0.01
REL_L2_MAX_FP32 = 0.25

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def mxfp4_even_scale(amax: torch.Tensor) -> torch.Tensor:
    """Quark ``even`` E8M0 byte of FP32 block maxima, as int32 (>= 1)."""
    bits = amax.float().contiguous().view(torch.int32)
    return (((bits + 0x200000) >> 23) & 255).sub(2).clamp(min=1)


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, K]`` -> (e2m1 codes ``[R, K/2]`` uint8, low nibble first, E8M0 bytes
    ``[R, K/32]`` uint8): Quark even scale, RNE e2m1."""
    rows, k = x.shape
    b = x.float().reshape(rows, k // BLOCK, BLOCK)
    byte = mxfp4_even_scale(b.abs().amax(-1, keepdim=True))
    a = (b.abs() / torch.exp2(byte.float() - 127)).clamp(max=6)
    grid = torch.tensor(E2M1, device=x.device)
    # nearest magnitude, ties to the even code
    d = (a[..., None] - grid).abs() + 1e-6 * (torch.arange(8, device=x.device) & 1)
    c = d.argmin(-1).to(torch.uint8) | (torch.signbit(b).to(torch.uint8) << 3)
    c = c.reshape(rows, k)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous(), byte.squeeze(-1).to(
        torch.uint8
    )


def dequantize_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """``[.., K/2]`` e2m1 codes x ``[.., K/32]`` E8M0 bytes -> FP32 ``[.., K]``."""
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=codes.device)
    v = torch.stack([lut[(codes & 15).long()], lut[(codes >> 4).long()]], -1)
    scale = torch.exp2(scales.float() - 127).repeat_interleave(BLOCK, -1)
    return v.flatten(-2) * scale


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[R, K]`` -> (E4M3 codes ``[R, K]``, E8M0 bytes ``[R, K/32]``):
    ``ceil(log2(max(amax, 2^-127 * 448) / 448)) + 127``, codes rounded to nearest
    even."""
    rows, k = x.shape
    b = x.float().reshape(rows, k // BLOCK, BLOCK)
    amax = b.abs().amax(-1)
    exp = torch.ceil(torch.log2(torch.clamp(amax / E4M3_MAX, min=2.0**-127)))
    codes = (b * torch.exp2(-exp)[..., None]).to(torch.float8_e4m3fn)
    return codes.reshape(rows, k), (exp + 127).to(torch.uint8)


def dequantize_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """E4M3 codes ``[R, K]`` and E8M0 bytes ``[R, K/32]`` -> FP32."""
    scale = torch.exp2(scales.float() - 127).repeat_interleave(BLOCK, -1)
    return codes.float() * scale


def unshuffle_scales(s: torch.Tensor, rows: int, k32: int) -> torch.Tensor:
    """AITER's ``e8m0_shuffle`` layout (``[pad32(rows), k32]``) back to row-major
    ``[rows, k32]``."""
    t = s.reshape(-1)[: (rows + 31) // 32 * 32 * k32]
    t = t.view(-1, k32 // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2)
    return t.reshape(-1, k32)[:rows]


def swiglu_oai(hidden: torch.Tensor, intermediate: int = I) -> torch.Tensor:
    gate = hidden[..., :intermediate].clamp(max=SWIGLU_LIMIT)
    up = hidden[..., intermediate:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    return gate * torch.sigmoid(SWIGLU_ALPHA * gate) * (up + SWIGLU_BETA)


def moe_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    rows: torch.Tensor,
    *,
    x_mxfp4: bool,
    intermediate: str,
) -> torch.Tensor:
    """The routed output rows ``rows`` in FP32 (``[len(rows), H]``) from the
    unshuffled MXFP4 weights. ``x_mxfp4``: round the activation through MXFP4
    first; ``intermediate``: ``"fp32"`` or ``"mxfp4"`` rounding of the SwiGLU
    output. ``topk_weights`` already carry the routed scaling."""
    assert intermediate in ("fp32", "mxfp4"), intermediate
    xs = x[rows].float()
    if x_mxfp4:
        xs = dequantize_mxfp4(*quantize_mxfp4(xs))
    out = torch.zeros((len(rows), x.shape[1]), device=x.device, dtype=torch.float32)
    for slot in range(topk_ids.shape[1]):
        experts = topk_ids[rows, slot]
        for expert in experts.unique().tolist():
            sel = (experts == expert).nonzero().flatten()
            act = swiglu_oai(xs[sel] @ dequantize_mxfp4(w13[expert], w13_scales[expert]).T)
            if intermediate == "mxfp4":
                act = dequantize_mxfp4(*quantize_mxfp4(act))
            down = act @ dequantize_mxfp4(w2[expert], w2_scales[expert]).T
            out[sel] += topk_weights[rows[sel], slot].float().unsqueeze(1) * down
    return out


def shared_gateup_reference(xq, xs, w, ws):
    """The shared expert's SwiGLU output in FP32 from row-major MXFP8 operands
    (``xq`` / ``w`` codes, ``xs`` / ``ws`` E8M0 bytes ``[rows, K/32]``)."""
    gu = dequantize_mxfp8(xq, xs) @ dequantize_mxfp8(w, ws).t()
    return swiglu_oai(gu, w.shape[0] // 2)


def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    """The fixed-order top-k sum of ``[M, topk, H]`` BF16 partial rows in FP32,
    slot 0 first (``reduce_bf16``'s order); ``bf16`` of it is the routed output."""
    total = partials[:, 0].float()
    for k in range(1, partials.shape[1]):
        total = total + partials[:, k].float()
    return total


def compare(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    """Cosine similarity and relative L2 error of ``got`` against ``ref``."""
    g, r = got.float().flatten(), ref.float().flatten()
    return {
        "cos": torch.nn.functional.cosine_similarity(g, r, dim=0).item(),
        "rel_l2": ((g - r).norm() / r.norm()).item(),
    }


def row_cos(got: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per-row cosine similarity."""
    return torch.nn.functional.cosine_similarity(got.float(), ref.float(), dim=1)
