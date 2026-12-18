# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract: the Ergo MoE router (gate GEMM through top-8) and the routing inputs of the local experts
(``moe/mxfp4_relu2_norm_h8192_i4096_e32_top8``): the expert sort and the MXFP8 activations.

Router. logits = x bf16 [M, 8192] @ W bf16 [256, 8192]^T summed in fp32 (fp64 here; the kernels sum in their own order,
so logits agree to ~1e-6 relative). s = rcp(1 + exp2(-log2(e) * logit)) in fp32; the choice is s + bias (fp32
``e_score_correction_bias``); the 8 largest choices win, slots by choice descending, equal choices by lower expert id
(AITER's ``biased_grouped_topk`` orders slots the same way and differs only on exact ties); weights =
s[ids] * (routed_scaling_factor / sum) with the 8-term fp32 sum in slot order. Tests: ids equal wherever the 8th and
9th choice of a row differ by more than the logit error can move them; weights to 4 ulp.

Sort (``sort_rows`` of the experts host, bit for bit given the same top-8): the routes of local expert
e = id - expert_offset in [0, ne) in route order (token, slot ascending), each expert padded to whole ``block_m`` row
blocks in expert order: ids[row] = token | slot << 24, wts[row] = weight; padding rows token ``M`` weight 0; rows
``max_blocks(M, block_m, ne) * block_m``; eids[block] = the block's expert (blocks past the last: ne - 1);
nv = padded row count.

Activations: the expert package's ``quantize_mxfp8`` of the bf16 rows (e4m3 codes, e8m0 per 32 columns), bit for bit.
"""
import torch

E, H, TOPK, NE = 256, 8192, 8, 32
_LOG2E = 1.44269504088896340736


def max_blocks(n_tokens: int, block_m: int, ne: int = NE) -> int:
    pairs = n_tokens * TOPK
    return pairs // block_m + min(ne, pairs)


def logits_reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x.double() @ w.double().t()).float()


def sigmoid_reference(logits: torch.Tensor) -> torch.Tensor:
    y = (logits.double() * -_LOG2E).float()
    return 1.0 / (1.0 + torch.exp2(y))


def top8_reference(logits: torch.Tensor, bias: torch.Tensor, routed_scaling_factor: float = 1.0):
    """(weights fp32 [M, 8], ids int32 [M, 8]) from fp32 logits [M, 256] and the fp32 correction bias [256]."""
    sig = sigmoid_reference(logits)
    choice = sig + bias
    bits = choice.view(torch.int32).long()
    key = (bits ^ ((bits >> 31) & 0x7FFFFFFF)) + 2**31  # order-preserving, non-negative
    ids = torch.topk(key * 256 + (255 - torch.arange(E, device=logits.device)), TOPK, dim=-1, sorted=True)[1]
    picked = sig.gather(1, ids)
    total = picked[:, 0].clone()
    for k in range(1, TOPK):
        total = total + picked[:, k]
    scale = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=logits.device)
    return picked * (scale / total)[:, None], ids.to(torch.int32)


def top8_margin(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The gap between each row's 8th and 9th largest choice (where an id may legitimately differ when it is tiny)."""
    choice = sigmoid_reference(logits) + bias
    v = torch.topk(choice, TOPK + 1, dim=-1, sorted=True)[0]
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


def sort_reference(topk_ids: torch.Tensor, topk_weights: torch.Tensor, block_m: int, ne: int = NE,
                   expert_offset: int = 0):
    """(ids, wts, eids, nv) of the local experts' sort (module docstring)."""
    n = topk_ids.shape[0]
    dev = topk_ids.device
    flat = topk_ids.reshape(-1).long() - expert_offset
    key = torch.where((flat >= 0) & (flat < ne), flat, torch.full_like(flat, ne))
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    counts = torch.zeros(ne + 1, dtype=torch.long, device=dev).scatter_add_(0, key, torch.ones_like(key))
    padded = (counts[:ne] + block_m - 1) // block_m * block_m
    nb = max_blocks(n, block_m, ne)
    ms = nb * block_m
    local = sorted_key < ne
    expert = sorted_key.clamp(max=ne - 1)
    rank = torch.arange(flat.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[sorted_key]
    row = torch.where(local, (torch.cumsum(padded, 0) - padded)[expert] + rank, torch.full_like(rank, ms))
    ids = torch.full((ms + 1,), n, dtype=torch.int32, device=dev)
    wts = torch.zeros(ms + 1, dtype=torch.float32, device=dev)
    ids.scatter_(0, row, ((order // TOPK) | ((order % TOPK) << 24)).int())
    wts.scatter_(0, row, topk_weights.reshape(-1).float()[order])
    blocks = torch.cumsum(padded // block_m, 0)
    eids = torch.searchsorted(blocks, torch.arange(nb, device=dev), right=True).clamp(max=ne - 1).int()
    return ids[:ms], wts[:ms], eids, padded.sum().view(1).int()


def shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """The gate in the kernels' layout [16-row fragment, 32-K step, lane, 8] (lane = 16 * (k // 8 % 4) + row % 16),
    as [256, 8192] (a bit-exact permutation, made once at load)."""
    return w.view(E // 16, 16, H // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(E, H)


def unshuffle_weight(ws: torch.Tensor) -> torch.Tensor:
    return ws.view(E // 16, H // 32, 4, 16, 8).permute(0, 3, 1, 2, 4).contiguous().view(E, H)


def router_reference(x, w, bias, routed_scaling_factor=1.0):
    """(weights, ids, logits) for bf16 x [M, 8192], bf16 w [256, 8192], fp32 bias [256]."""
    logits = logits_reference(x, w)
    weights, ids = top8_reference(logits, bias, routed_scaling_factor)
    return weights, ids, logits
