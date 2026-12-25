# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract: the MoE router (gate GEMM through top-8) of a rank that holds all 256 experts, and the inputs its
routed MXFP8 experts read (the expert sort, the MXFP8 rows and their sorted scales).

Router. logits = x bf16 [M, 6144] @ W bf16 [256, 6144]^T summed in fp32 (fp64 here; the kernel sums in its own order,
so logits agree to ~1e-6 relative). s = rcp(1 + exp2(-log2(e) * logit)) in fp32; the choice is s + bias (fp32
``e_score_correction_bias``); the 8 largest choices win, slots by choice descending, equal choices by lower expert id;
weights = s[ids] * (routed_scaling_factor / sum) with the 8-term fp32 sum in slot order. Tests: ids equal wherever the
choices differ by more than the logit error can move them; weights to 1e-6 relative.

Sort, bit for bit given the same top-8: the routes of expert e in route order (token, slot ascending), each expert with
routes padded to whole ``block_m`` row blocks, experts ascending: ids[row] = token | slot << 24, weights[row] = weight;
padding rows ``M | 8 << 24``, weight 0; block_experts[block] = the block's expert; num_valid = [padded rows, M]. Rows
and blocks past num_valid[0] are not written.

Activations, bit for bit: e4m3 codes [M, 6144] and e8m0 per 32 columns, row-major [M, 192] and, for every route row, in
the experts' sorted 32-row tiles (``scale_index``); padding rows' sorted scales are not written.
"""
import torch

E, H, TOPK = 256, 6144, 8
NS = H // 32
_LOG2E = 1.44269504088896340736


def sorted_rows(n_tokens: int, block_m: int) -> int:
    """The row capacity of the sort (AITER ``moe_sorting``'s allocation)."""
    return -(-(n_tokens * TOPK + E * block_m - TOPK) // block_m) * block_m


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


def sort_reference(topk_ids: torch.Tensor, topk_weights: torch.Tensor, block_m: int):
    """(ids, weights, block_experts, num_valid, row of each route) of the sort, the first three up to the valid rows."""
    n = topk_ids.shape[0]
    dev = topk_ids.device
    key = topk_ids.reshape(-1).long()
    order = torch.argsort(key, stable=True)
    counts = torch.bincount(key, minlength=E)
    padded = (counts + block_m - 1) // block_m * block_m
    nv = int(padded.sum())
    rank = torch.arange(key.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[key[order]]
    row = (torch.cumsum(padded, 0) - padded)[key[order]] + rank
    ids = torch.full((nv,), n | TOPK << 24, dtype=torch.int32, device=dev)
    wts = torch.zeros(nv, dtype=torch.float32, device=dev)
    ids[row] = ((order // TOPK) | ((order % TOPK) << 24)).int()
    wts[row] = topk_weights.reshape(-1).float()[order]
    route_row = torch.empty_like(row)
    route_row[order] = row
    eids = torch.repeat_interleave(torch.arange(E, device=dev), padded // block_m).int()
    return ids, wts, eids, torch.tensor([nv, n], dtype=torch.int32, device=dev), route_row


def scale_index(rows: torch.Tensor) -> torch.Tensor:
    """Byte offsets [len(rows), 192] of sorted rows' e8m0 in the experts' 32-row scale tiles (AITER
    ``mx_scale_shuffle_idx``)."""
    x = rows.long()[:, None]
    y = torch.arange(NS, device=rows.device)[None]
    return (x // 32 * NS) * 32 + y // 8 * 256 + y % 4 * 64 + x % 16 * 4 + y % 8 // 4 * 2 + x % 32 // 16


def shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """The gate in the kernel's layout [16-row fragment, 32-K step, lane, 8] (lane = 16 * (k // 8 % 4) + row % 16),
    as [256, 6144] (a bit-exact permutation, made once at load)."""
    return w.view(E // 16, 16, NS, 4, 8).permute(0, 2, 3, 1, 4).contiguous().view(E, H)


def unshuffle_weight(ws: torch.Tensor) -> torch.Tensor:
    return ws.view(E // 16, NS, 4, 16, 8).permute(0, 3, 1, 2, 4).contiguous().view(E, H)
