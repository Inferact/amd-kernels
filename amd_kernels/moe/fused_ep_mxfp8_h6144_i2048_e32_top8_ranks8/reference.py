# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference of the expert-parallel MXFP8 routed experts (GLM-5.4 EP8): the contract the tests check (never
called in serving), and the kernel weight layouts.

Expert ids are global and rank-major: expert ``g`` lives on rank ``g // epr`` as its local expert ``g % epr``
(``epr`` = 32 for 256 experts over 8 ranks); an id outside ``[0, epr * world)`` is not routed and contributes zero.

Operands. Activations MXFP8: e4m3 codes ``[M, 6144]`` with one e8m0 byte per 32 columns (``[M, 192]``); bf16 inputs
are quantized as ``quantize_mxfp8``. Weights MXFP8 (e4m3, one e8m0 per 1x32 K block), checkpoint layouts
``w13 [E, 2*2048, 6144]`` (gate rows, then up rows), ``w13_scale [E, 4096, 192]``, ``w2 [E, 6144, 2048]``,
``w2_scale [E, 6144, 64]``.

Numerics, per (token, slot) route of expert e: ``gate, up = x @ w13[e].T`` in fp32; ``act = silu(gate) * up`` in fp32
(standard SwiGLU, no clamp); ``act`` is quantized to MXFP8 per 32 columns (same rule); ``slot = bf16(w_route *
(q @ w2[e].T))``. ``out[t] = bf16(sum over the 8 slots in slot order, fp32)``. The kernels accumulate in another order,
so a bf16 slot or a code of ``act`` may differ near a rounding tie: the tests bound the cosine (each row >= 0.9999,
the output >= 0.99999 from 16 rows, >= 0.99996 below) and check two runs and a graph replay bit for bit. The optional shared expert (MXFP8, the
same shapes and numerics, weight 1) is a ninth slot summed after the routed ones.
"""

import torch

H, I, E, TOPK = 6144, 2048, 32, 8  # noqa: E741


def dequant_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 ``[.., K]`` (fp8 or u8 view) + e8m0 ``[.., K/32]`` -> f32 ``[.., K]``."""
    if codes.dtype == torch.uint8:
        codes = codes.view(torch.float8_e4m3fn)
    return codes.float() * torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """f32 / bf16 ``[M, K]`` -> e4m3 codes ``[M, K]``, e8m0 bytes ``[M, K/32]`` (the exponent of
    ``ceil_pow2(amax * fp32(1 / 448))``, at least 1)."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, k)
    return codes.to(torch.float8_e4m3fn), e.to(torch.uint8)


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate.float()) * up.float()


def experts_reference(x_codes, x_scales, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids, *,
                      return_slots=False) -> torch.Tensor:
    """bf16 ``[M, 6144]``: the weighted sum of each token's 8 experts over one rank's local experts (checkpoint-layout
    weights; an id outside [0, E_local) contributes zero); ``return_slots``: the bf16 ``[M, 8, 6144]`` slots."""
    m = x_codes.shape[0]
    x = dequant_mxfp8(x_codes, x_scales)
    slots = torch.zeros((m, topk_ids.shape[1], w2.shape[1]), dtype=torch.bfloat16, device=x.device)
    for e in topk_ids.unique().tolist():
        if not 0 <= e < w13.shape[0]:
            continue
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        gu = x[t] @ dequant_mxfp8(w13[e], w13_scale[e]).t()
        q = dequant_mxfp8(*quantize_mxfp8(silu_mul(gu[:, :I], gu[:, I:])))
        y = q @ dequant_mxfp8(w2[e], w2_scale[e]).t()
        slots[t, s] = (y * topk_weights[t, s].float().unsqueeze(1)).bfloat16()
    if return_slots:
        return slots
    return _ordered_sum(slots)


def _ordered_sum(slots: torch.Tensor) -> torch.Tensor:
    acc = slots[:, 0].float()
    for s in range(1, slots.shape[1]):
        acc = acc + slots[:, s].float()
    return acc.bfloat16()


def shared_reference(x_codes, x_scales, w13, w13_scale, w2, w2_scale) -> torch.Tensor:
    """bf16 ``[M, 6144]``: the MXFP8 shared expert of every token (weight 1), numerics as a routed slot."""
    gu = dequant_mxfp8(x_codes, x_scales) @ dequant_mxfp8(w13, w13_scale).t()
    q = dequant_mxfp8(*quantize_mxfp8(silu_mul(gu[:, :I], gu[:, I:])))
    return (q @ dequant_mxfp8(w2, w2_scale).t()).bfloat16()


def ep_reference(x_codes, x_scales, weights, topk_weights, topk_ids, shared_expert=None) -> torch.Tensor:
    """bf16 ``[M, 6144]`` of a source rank's ``M`` tokens: ``weights`` is one ``(w13, w13_scale, w2, w2_scale)`` tuple
    of checkpoint-layout tensors per rank (equal expert counts), ``topk_ids`` global rank-major ids. ``shared_expert``:
    the source rank's MXFP8 shared expert ``(w13, w13_scale, w2, w2_scale)``, summed after the 8 routed slots."""
    slots = None
    for owner, w in enumerate(weights):
        local = topk_ids - owner * w[0].shape[0]
        part = experts_reference(x_codes, x_scales, *w, topk_weights, local, return_slots=True)
        slots = part if slots is None else slots + part
    if shared_expert is not None:
        slots = torch.cat([slots, shared_reference(x_codes, x_scales, *shared_expert)[:, None]], dim=1)
    return _ordered_sum(slots)


# --- kernel layouts (pure permutations of the checkpoint bytes) ---------------------------------------------------

def w13_layout(w: torch.Tensor) -> torch.Tensor:
    """``[E, 2I, H]`` u8 -> ``[E, I/16, 2 (gate, up), H/64, chunk 4, nlane 16, 16 B]``: per 16-column tile the gate
    and up 16-row x 128-K fragments (2 KB each: two 64-K halves of 4 x 16-byte chunks per lane, in the lane order of
    ``v_mfma_scale_f32_16x16x128_f8f6f4``). Same bytes as ``moe/mxfp8_h6144_i2048_e32_top8.layout.w13_layout``."""
    e = w.shape[0]
    assert tuple(w.shape[1:]) == (2 * I, H) and w.dtype == torch.uint8
    return w.view(e, 2, I // 16, 16, H // 64, 4, 16).permute(0, 2, 1, 4, 5, 3, 6).contiguous()


def w2_layout(w: torch.Tensor) -> torch.Tensor:
    """``[E, H, I]`` u8 -> ``[E, H/16, I/64, chunk 4, nlane 16, 16 B]``."""
    e = w.shape[0]
    assert tuple(w.shape[1:]) == (H, I) and w.dtype == torch.uint8
    return w.view(e, H // 16, 16, I // 64, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous()


def w13_scale_layout(s: torch.Tensor) -> torch.Tensor:
    """``[E, 2I, H/32]`` u8 -> ``[E, I/16, H/256, kblock 4, nlane 16, khalf 2, gu 2]``: one dword per lane and two
    128-K steps holds a 16-column tile's gate and up scales (byte ``2 * (k % 2) + gu``)."""
    e = s.shape[0]
    assert tuple(s.shape[1:]) == (2 * I, H // 32) and s.dtype == torch.uint8
    return s.view(e, 2, I // 16, 16, H // 256, 2, 4).permute(0, 2, 4, 6, 3, 5, 1).contiguous()


def w2_scale_layout(s: torch.Tensor) -> torch.Tensor:
    """``[E, H, I/32]`` u8 -> ``[E, H/32, I/256, kblock 4, nlane 16, khalf 2, rowhalf 2]`` (byte ``2 * (k % 2) + n16 %
    2``). Same bytes as ``moe/mxfp8_h6144_i2048_e32_top8.layout.w2_scale_layout``."""
    e = s.shape[0]
    assert tuple(s.shape[1:]) == (H, I // 32) and s.dtype == torch.uint8
    return s.view(e, H // 32, 2, 16, I // 256, 2, 4).permute(0, 1, 4, 6, 3, 5, 2).contiguous()
