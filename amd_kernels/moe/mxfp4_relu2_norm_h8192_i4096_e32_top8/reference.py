# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Torch reference of the routed experts: the contract the tests check (never called in serving).

Operands. Activations MXFP8: e4m3 codes ``[M, 8192]`` with one e8m0 byte per 32 columns (row-major ``[M, 256]``).
Weights MXFP4: e2m1 codes packed two per byte along K (low nibble first) with one e8m0 per 32 K; checkpoint layouts
``w1 [E, 4096, 4096]`` (gate-only), ``w1_scale [E, 4096, 256]``, ``w2 [E, 8192, 2048]``, ``w2_scale [E, 8192, 128]``,
E = 32 local experts by default (EPLB or EP4: up to 64; E is the first dimension of the weights). Per-expert output norm
scales ``norm_scale [E, 8192]`` fp32. The kernels read the weights in the layouts of AITER's ``shuffle_weight_a16w4`` /
``shuffle_scale_a16w4`` with ``gate_up=False`` (``w1_layout`` and ``w2_layout`` here are the weight permutations).

Numerics, per (token, slot) route of expert e: ``g = x @ w1[e].T`` in fp32; ``act = relu(g)^2`` in fp32; ``act`` is
quantized to MXFP8 per 32 columns: e8m0 = the exponent of ``ceil_pow2(amax * fp32(1 / 448))`` (at least 1) and e4m3
codes (nearest even, saturating) of ``act * 2^(127 - e8m0)``; ``y = bf16(q @ w2[e].T)``; the slot is
``bf16(y * rsqrt(mean(y^2) + eps) * norm_scale[e])`` with the mean over the row in fp32.
``out[t] = bf16(sum over the 8 slots in slot order of w_route * slot, fp32)``. The kernels accumulate in another order
and the row's square sum is the kernel's own tree with the hardware rsqrt, so a bf16 slot or a code of ``act`` may
differ near a rounding tie: the tests bound the cosine over the output >= 0.99999 (each row >= 0.9999) and check two
runs, and a graph replay, bit for bit.
"""

import torch

H, I, E, TOPK = 8192, 4096, 32, 8
_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Row-major MXFP4 (``[.., K/2]`` u8, ``[.., K/32]`` e8m0 u8) -> f32 ``[.., K]``."""
    lut = torch.cat([_GRID, -_GRID]).to(codes.device)
    v = torch.stack([lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], dim=-1).flatten(-2)
    return v * torch.exp2(scales.float() - 127.0).repeat_interleave(32, dim=-1)


def dequant_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """e4m3 ``[M, K]`` + e8m0 ``[M, K/32]`` -> f32 ``[M, K]``."""
    m, k = codes.shape
    v = codes.float().reshape(m, k // 32, 32)
    return (v * torch.exp2(scales.float() - 127.0).unsqueeze(-1)).reshape(m, k)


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


def relu2(g: torch.Tensor) -> torch.Tensor:
    return torch.relu(g.float()).square()


def expert_rows(x, w1, w1_scale, w2, w2_scale, e) -> torch.Tensor:
    """bf16 ``[rows, 8192]``: expert ``e``'s unnormalized output of the f32 rows ``x``."""
    g = x @ dequant_mxfp4(w1[e], w1_scale[e]).t()
    q = dequant_mxfp8(*quantize_mxfp8(relu2(g)))
    return (q @ dequant_mxfp4(w2[e], w2_scale[e]).t()).bfloat16()


def rmsnorm_slot(y: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """bf16 ``y * rsqrt(mean(y^2) + eps) * scale`` per row, in fp32 with one rounding."""
    yf = y.float()
    return (yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + eps) * scale.float()).bfloat16()


def experts_reference(
    x_codes, x_scales, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, *, return_slots=False
) -> torch.Tensor:
    """bf16 ``[M, 8192]``: the route-weighted sum of each token's 8 normalized slots (module docstring; an id outside
    [0, E) is not routed and contributes zero); ``return_slots``: the unnormalized bf16 ``[M, 8, 8192]`` slots
    ``y`` instead."""
    m = x_codes.shape[0]
    x = dequant_mxfp8(x_codes, x_scales)
    slots = torch.zeros((m, topk_ids.shape[1], H), dtype=torch.bfloat16, device=x.device)
    normed = torch.zeros_like(slots)
    for e in topk_ids.unique().tolist():
        if not 0 <= e < w1.shape[0]:
            continue
        t, s = torch.nonzero(topk_ids == e, as_tuple=True)
        y = expert_rows(x[t], w1, w1_scale, w2, w2_scale, e)
        slots[t, s] = y
        normed[t, s] = rmsnorm_slot(y, norm_scale[e], eps)
    if return_slots:
        return slots
    return weighted_sum(normed, topk_weights, topk_ids, w1.shape[0])


def weighted_sum(normed: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor, ne: int) -> torch.Tensor:
    """bf16 of the route-weighted slots summed in slot order in fp32 (slots of ids outside [0, ne) count as zero)."""
    routed = ((topk_ids >= 0) & (topk_ids < ne)).float()
    acc = normed[:, 0].float() * (topk_weights[:, 0].float() * routed[:, 0]).unsqueeze(1)
    for s in range(1, normed.shape[1]):
        acc = acc + normed[:, s].float() * (topk_weights[:, s].float() * routed[:, s]).unsqueeze(1)
    return acc.bfloat16()


def w1_layout(w1: torch.Tensor) -> torch.Tensor:
    """``[E, I, H/2]`` u8 -> ``[E, I/16, H/128, klane 4, nlane 16, 16 B]``."""
    e, n, half_k = w1.shape
    return w1.view(e, n // 16, 16, half_k // 64, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous()


def w2_layout(w2: torch.Tensor) -> torch.Tensor:
    """``[E, H, I/2]`` u8 -> ``[E, H/16, I/128, klane 4, nlane 16, 16 B]``."""
    e, n, half_k = w2.shape
    return w2.view(e, n // 16, 16, half_k // 64, 4, 16).permute(0, 1, 3, 4, 2, 5).contiguous()


def unpack_rows(q: torch.Tensor, s: torch.Tensor, rows: int, k: int = I) -> tuple[torch.Tensor, torch.Tensor]:
    """The MXFP8 operand layout of the sorted rows (GEMM2's input) -> row-major codes ``[rows, k]`` and e8m0
    ``[rows, k / 32]``. Per 16-row block and 128-K step: ``[half 2][lane 64][16 B]`` with lane =
    16 * (K % 64 // 16) + row and half = K // 64 % 2; the e8m0 words (4 bytes = 4 K groups) as ``[step][row]``."""
    steps = k // 128
    c = q.view(rows // 16, steps, 2, 4, 16, 16).permute(0, 4, 1, 2, 3, 5).reshape(rows, k)
    e = s.view(rows // 16, steps, 16, 4).permute(0, 2, 1, 3).reshape(rows, k // 32)
    return c, e


def ring_plan(loads: list[int], copied: list[int]) -> list[int]:
    """The ring placement's flows: ``moved[b]`` of block b's ``loads[b]`` picked experts (``copied[b]`` of them with a
    copy on rank b + 1) run on rank b + 1, the smallest flow whose busiest rank reaches the smallest T within 8 of the
    uncapped min-max bound; none: nothing moves."""
    nb = len(loads)
    tm = -(-sum(loads) // nb)
    for end in range(nb):
        arc = 0
        for n in range(1, nb):
            arc += loads[(end - n + 1) % nb]
            tm = max(tm, -(-arc // (n + 1)))
    for t in range(tm, tm + 8):
        moved = []
        for end in range(nb):
            arc, c = 0, 0
            for n in range(1, nb + 1):
                arc += loads[(end - n + 1) % nb]
                c = max(c, arc - n * t)
            moved.append(c)
        if all(m <= c for m, c in zip(moved, copied)):
            return moved
    return [0] * nb


def ring_cost_movers(costs: list[int], masks: list[int], block: int = E) -> set[int]:
    """The cost plan's movers (global expert ids run on the next rank): block b's load is the sum of its ``costs``
    (0: not picked), its flow the smallest that meets the min-max bound on the ring, and of its first 8 picked experts
    with a copy (``masks[b]``) the subset whose cost is nearest to that flow moves (ties: the smallest subset code,
    bit j the j-th candidate)."""
    nb = len(masks)
    loads = [sum(costs[b * block : (b + 1) * block]) for b in range(nb)]
    arcs = [[sum(loads[(end - i) % nb] for i in range(n)) for n in range(1, nb + 1)] for end in range(nb)]
    t = max(-(-arc // min(n + 1, nb)) for row in arcs for n, arc in enumerate(row, 1))
    movers = set()
    for b, row in enumerate(arcs):
        flow = max(0, *(arc - n * t for n, arc in enumerate(row, 1)))
        hot = [e for e in range(b * block, (b + 1) * block) if costs[e] and masks[b] >> e % block & 1][:8]
        cost = [sum(costs[e] for j, e in enumerate(hot) if code >> j & 1) for code in range(1 << len(hot))]
        best = min(range(len(cost)), key=lambda code: (abs(cost[code] - flow), code))
        movers |= {e for j, e in enumerate(hot) if best >> j & 1}
    return movers


def ring_slots(topk_ids: torch.Tensor, masks: list[int], copy_slots: list[int], rank: int,
               block: int = E, ranks: int = 8, by_cost: bool = False) -> torch.Tensor:  # fmt: skip
    """Local slot of every pair (global ids ``topk_ids``) on ``rank`` under the ring placement: ``masks[b]``: block
    b's experts with a copy on rank b + 1; ``copy_slots[i]``: the copy slot of block ``rank - 1``'s expert i. Of a
    block's picked experts with a copy, the ``ring_plan`` count, highest-indexed first, run on the next rank, or with
    ``by_cost`` the ``ring_cost_movers`` of the costs ``16 + 10 (blocks of 16 picks - 1) + picks // 2``;
    own expert i -> slot i, a copy -> ``block + copy_slots[i]``, elsewhere -1."""
    ids = topk_ids.flatten().tolist()
    picked = sorted({e for e in ids if e >= 0})
    by_block = [[e % block for e in picked if e // block == b] for b in range(ranks)]
    hot = [[i for i in p if masks[b] >> i & 1] for b, p in enumerate(by_block)]
    moved = ring_plan([len(p) for p in by_block], [len(h) for h in hot])
    movers = {b * block + i for b in range(ranks) for i in sorted(hot[b], reverse=True)[: moved[b]]}
    if by_cost:
        picks = [ids.count(e) for e in range(ranks * block)]
        costs = [n and 16 + 10 * (-(-n // 16) - 1) + n // 2 for n in picks]
        movers = ring_cost_movers(costs, masks, block)
    prev = (rank - 1) % ranks

    def slot(e):
        if e < 0:
            return -1
        b, i = divmod(e, block)
        if b == rank:
            return -1 if e in movers else i
        if b == prev and e in movers:
            return block + copy_slots[i]
        return -1

    return torch.tensor([slot(e) for e in ids], dtype=torch.int32).view(topk_ids.shape)
