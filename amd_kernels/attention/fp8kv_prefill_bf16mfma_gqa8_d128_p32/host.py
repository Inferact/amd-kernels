# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, split choice and launch of the paged FP8-KV prefill attention with bf16 queries.

The split-K makespan model (``plan_splits``) follows the one of AITER's gfx950 FlyDSL fp8 flash-attention wrapper.
"""

import functools

import torch

from .op_combine import dualwave_splitk_workspace_elems

H, HKV, D, PAGE = 8, 1, 128, 32
BLOCK_M, BLOCK_N = 256, 64
SPLITS = tuple(range(1, 17))
# Lazy rescale: the running max moves only when a tile max exceeds it by more than 2^8 (P stays below 2^8 in bf16).
RESCALE_LOG2 = 8.0
_FIXED_TILES = 10.0  # per-workgroup fixed cost in KV-tile units
_MIN_TILES_PER_SPLIT = 8
_XCDS = 8
# Time of a KV tile against the share of an XCD's CUs that run a workgroup, relative to an XCD at most half busy
# (MI355X, one sequence over 83K keys at 1 split: 1.82 / 2.03 / 2.25 / 2.41 / 2.45 ms at 128 / 192 / 224 / 248 / 256
# workgroups).
_BUSY_TILE_TIME = ((0.5, 1.0), (0.75, 1.115), (0.875, 1.237), (0.969, 1.331), (1.0, 1.353))
_SPLIT_COST = 12.0  # split-K partial store + combine, in tile units
_PER_SPLIT_COST = 1.0


@functools.cache
def _module(splits: int, new_kv: bool = False):
    from .kernel import build_fp8kv_prefill_bf16mfma_module

    return build_fp8kv_prefill_bf16mfma_module(
        num_heads=H, head_dim=D, num_kv_heads=HKV, rescale_threshold=RESCALE_LOG2, num_kv_splits=splits,
        block_m=BLOCK_M, new_kv=new_kv)


@functools.cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _tile_time(busy: float) -> float:
    lo_b, lo_t = _BUSY_TILE_TIME[0]
    if busy <= lo_b:
        return lo_t
    for hi_b, hi_t in _BUSY_TILE_TIME[1:]:
        if busy <= hi_b:
            return lo_t + (hi_t - lo_t) * (busy - lo_b) / (hi_b - lo_b)
        lo_b, lo_t = hi_b, hi_t
    return lo_t


def _plan_no_prefix(num_seqs: int, max_seqlen_q: int, tiles: int, cus: int) -> int:
    """One sequence without a cached prefix: a q-block reads only the keys up to its own rows, so the occupancy cost
    below does not hold; minimise rounds(s) * (fixed + tiles / s) over 1, 2, 4, 8 splits."""
    wgs = H * -(-max_seqlen_q // BLOCK_M) * num_seqs

    def makespan(s):
        return -(-wgs * s // cus) * (6.0 + -(-tiles // s))

    best = min((s for s in (1, 2, 4, 8) if s == 1 or tiles // s >= _MIN_TILES_PER_SPLIT), key=makespan)
    return best if best == 1 or makespan(best) <= 0.9 * makespan(1) else 1


@functools.lru_cache(maxsize=256)
def plan_splits(num_seqs: int, max_seqlen_q: int, max_seqlen_kv: int, cus: int = 256,
                total_q: int | None = None) -> int:
    """KV splits per (sequence, q-block, head).

    Every XCD runs one workgroup per q-block and split (grid x = head = XCD), ``cus / 8`` at a time, in rounds of
    equal pieces; a round costs ``fixed + tiles / s`` tiles at the tile time of its busy share. ``total_q`` (the
    packed query rows of the batch): the grid has ``num_seqs * ceil(max_seqlen_q / BLOCK_M)`` q-blocks, but those
    past a shorter sequence's end exit at once; at most ``total_q // BLOCK_M + num_seqs`` blocks do work."""
    blocks = -(-max_seqlen_q // BLOCK_M) * num_seqs
    if total_q is not None:
        blocks = max(1, min(blocks, total_q // BLOCK_M + num_seqs))
    per_xcd = max(1, cus // _XCDS)
    tiles = -(-max_seqlen_kv // BLOCK_N)
    if num_seqs == 1 and max_seqlen_kv <= max_seqlen_q:
        return _plan_no_prefix(num_seqs, max_seqlen_q, tiles, cus)
    best, best_cost = 1, None
    for s in SPLITS:
        if s > 1 and tiles // s < _MIN_TILES_PER_SPLIT:
            break
        full, rem = divmod(blocks * s, per_xcd)
        rounds = full * _BUSY_TILE_TIME[-1][1] + (_tile_time(rem / per_xcd) if rem else 0.0)
        cost = rounds * (_FIXED_TILES + -(-tiles // s)) + (_SPLIT_COST if s > 1 else 0.0) + _PER_SPLIT_COST * s
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


def workspace_elems(num_seqs: int, max_seqlen_q: int, splits: int) -> int:
    return dualwave_splitk_workspace_elems(num_seqs, H, max_seqlen_q, splits, head_dim=D) if splits > 1 else 0


def v_image_bytes(num_tokens: int, num_seqs: int) -> int:
    """Bytes of the new tokens' V-image scratch (one 16 KiB image per 64-token tile of each sequence)."""
    return (num_tokens // BLOCK_N + num_seqs + 1) * BLOCK_N * D * 2


def fp8kv_prefill(q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q: int, max_seqlen_kv: int,
                  out, q_descale, k_descale, v_descale, softmax_scale: float, *, k_new=None, v_new=None,
                  splits: int | None = None, workspace=None, v_image=None):
    """Causal prefill attention of new tokens over their sequence's cached prefix and themselves.

    Args:
        q: ``[T, 8, 128]`` bf16 queries of every sequence, packed (``cu_seqlens_q``).
        kv_cache: the layer's cache ``[pages, 1, 32, 256]`` (per token K then V, e4m3 or uint8); any page stride.
        block_table: ``[seqs, max_pages]`` int32. seq_lens: ``[seqs]`` int32 KV length (prefix + new tokens).
        max_seqlen_q / max_seqlen_kv: host bounds of the batch (grid and split choice).
        out: ``[T, 8, 128]`` bf16.
        q_descale: None (the queries are bf16). k_descale / v_descale: fp32 ``[1]`` tensors.
        k_new / v_new: the new tokens' bf16 K and V ``[T, 1, 128]`` (any token stride, packed like q): the
            new tokens attend to these, and only the prefix (positions below ``seq_len - new``) comes from the
            cache. None: the new tokens' K/V are read back from the cache (e4m3).
        workspace / v_image: optional preallocated split-K (fp32) and V-image (``v_image_bytes`` uint8) scratch.
    """
    assert q_descale is None, "bf16 queries take no descale"
    new_kv = k_new is not None
    assert new_kv == (v_new is not None), "k_new and v_new go together"
    num_seqs = block_table.shape[0]
    if splits is None:
        splits = plan_splits(num_seqs, max_seqlen_q, max_seqlen_kv, _cu_count(q.device.index), q.shape[0])
    mod = _module(splits, new_kv)
    if splits > 1:
        n = workspace_elems(num_seqs, max_seqlen_q, splits)
        if workspace is None or workspace.numel() < n:
            workspace = torch.empty(n, dtype=torch.float32, device=q.device)
    extra = {}
    if new_kv:
        n = v_image_bytes(q.shape[0], num_seqs)
        if v_image is None or v_image.numel() * v_image.element_size() < n:
            v_image = torch.empty(n, dtype=torch.uint8, device=q.device)
        extra = dict(k_new=k_new.select(1, 0), v_new=v_new.select(1, 0), v_img=v_image)
    # the kernel reads the cache base and page stride only: a one-page view keeps the C-ABI shapes small
    base = kv_cache[:1].reshape(-1)
    mod(q.reshape(-1), base, block_table, out.reshape(-1), num_seqs, max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q, seq_lens_kv=seq_lens, page_stride=kv_cache.stride(0) * kv_cache.element_size(),
        softmax_scale=softmax_scale, q_descale=k_descale, k_descale=k_descale, v_descale=v_descale,
        workspace=workspace, stream=torch.cuda.current_stream(q.device), **extra)
    return out


def warm_up(device) -> None:
    """Compile every variant (split counts, with and without bf16 new K/V) with one call each."""
    dev = torch.device(device)
    lq = 512
    # One block-table entry per page of the whole sequence: the k_new=None calls read all lq tokens from the cache.
    kv = torch.zeros(lq // PAGE, 1, PAGE, 2 * D, dtype=torch.uint8, device=dev)
    bt = torch.arange(lq // PAGE, dtype=torch.int32, device=dev).view(1, -1)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    q = torch.zeros(lq, H, D, dtype=torch.bfloat16, device=dev)
    kn = torch.zeros(lq, 1, D, dtype=torch.bfloat16, device=dev)
    cu = torch.tensor([0, lq], dtype=torch.int32, device=dev)
    sl = torch.tensor([lq], dtype=torch.int32, device=dev)
    out = torch.empty(lq, H, D, dtype=torch.bfloat16, device=dev)
    for s in SPLITS:
        for new in (None, kn):
            fp8kv_prefill(q, kv, bt, cu, sl, lq, lq, out, None, one, one, D**-0.5, k_new=new, v_new=new, splits=s)
