# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, split choice and launch of the paged FP8-KV prefill attention with bf16 queries.

The split-K makespan model (``plan_splits``) follows the one of AITER's gfx950 FlyDSL fp8 flash-attention wrapper.

Given host lengths, a batch of several sequences may run as one launch per sequence (``plan_launches``). One launch
sizes its grid and split count from the batch maxima, so a sequence much shorter or longer than the others runs in idle,
skewed or under-split workgroups; one launch per sequence avoids that at the cost of the launches' own tails and of
``_LAUNCH_TILES`` per extra launch. The one-launch estimate sizes every workgroup by the batch maxima, so it
overestimates one launch when a sequence with few new tokens holds the longest prefix and the others bring many new
tokens over short prefixes; launching per sequence can then be slower.
"""

import functools
from collections.abc import Sequence

import torch

from .op_combine import dualwave_splitk_workspace_elems

H, HKV, D, PAGE = 8, 1, 128, 32
BLOCK_M, BLOCK_N = 256, 64
SPLITS = (1, 2, 4, 8)
PER_SEQUENCE_SPLITS = SPLITS + (16,)  # plan_launches: a short, long-prefix sequence alone fills more CUs
_FIXED_TILES = 6.0  # per-workgroup fixed cost in KV-tile units
_SPLIT_MARGIN = 0.9
_MIN_TILES_PER_SPLIT = 8
_LAUNCH_TILES = 23.0  # host cost of one more launch, in KV-tile units (plan_launches)


@functools.cache
def _module(splits: int, new_kv: bool = False):
    from .kernel import build_fp8kv_prefill_bf16mfma_module

    return build_fp8kv_prefill_bf16mfma_module(
        num_heads=H, head_dim=D, num_kv_heads=HKV, num_kv_splits=splits,
        block_m=BLOCK_M, new_kv=new_kv)


@functools.cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _makespan(num_seqs: int, max_seqlen_q: int, max_seqlen_kv: int, splits: int, cus: int) -> float:
    """rounds(s) * (fixed + tiles / s) in KV-tile units, every workgroup sized by the batch maxima."""
    wgs = H * -(-max_seqlen_q // BLOCK_M) * num_seqs
    tiles = -(-max_seqlen_kv // BLOCK_N)
    return -(-wgs * splits // cus) * (_FIXED_TILES + -(-tiles // splits))


def plan_splits(num_seqs: int, max_seqlen_q: int, max_seqlen_kv: int, cus: int = 256,
                splits: Sequence[int] = SPLITS) -> int:
    """KV splits per (sequence, q-block, head): minimise rounds(s) * (fixed + tiles / s) over ``splits``."""
    tiles = -(-max_seqlen_kv // BLOCK_N)

    def makespan(s):
        return _makespan(num_seqs, max_seqlen_q, max_seqlen_kv, s, cus)

    usable = [s for s in splits if s == 1 or tiles // s >= _MIN_TILES_PER_SPLIT]
    best = min(usable, key=makespan)
    return best if best == 1 or makespan(best) <= _SPLIT_MARGIN * makespan(1) else 1


def plan_launches(seqlens_q: Sequence[int], seqlens_kv: Sequence[int], cus: int = 256) -> tuple[int, ...] | None:
    """Split counts of one launch per sequence (``PER_SEQUENCE_SPLITS``), or None when one launch is no slower."""
    n = len(seqlens_q)
    if n < 2:
        return None
    mq, mk = max(seqlens_q), max(seqlens_kv)
    one = _makespan(n, mq, mk, plan_splits(n, mq, mk, cus), cus)
    per = tuple(plan_splits(1, t, L, cus, PER_SEQUENCE_SPLITS) for t, L in zip(seqlens_q, seqlens_kv))
    cost = sum(_makespan(1, t, L, s, cus) for t, L, s in zip(seqlens_q, seqlens_kv, per)) + _LAUNCH_TILES * (n - 1)
    return per if cost <= one else None


def workspace_elems(num_seqs: int, max_seqlen_q: int, splits: int) -> int:
    return dualwave_splitk_workspace_elems(num_seqs, H, max_seqlen_q, splits, head_dim=D) if splits > 1 else 0


def v_image_bytes(num_tokens: int, num_seqs: int) -> int:
    """Bytes of the new tokens' V-image scratch (one 16 KiB image per 64-token tile of each sequence)."""
    return (num_tokens // BLOCK_N + num_seqs + 1) * BLOCK_N * D * 2


def fp8kv_prefill(q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q: int, max_seqlen_kv: int,
                  out, q_descale, k_descale, v_descale, softmax_scale: float, *, k_new=None, v_new=None,
                  splits: int | None = None, workspace=None, v_image=None, seq_lens_host=None, k_norm: float = 0.0):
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
        seq_lens_host: optional host copies ``(new tokens, KV lengths)`` of every sequence (the values of
            ``cu_seqlens_q`` and ``seq_lens``). With them and ``splits`` None, a batch of several sequences may run as
            one launch per sequence (``plan_launches``); each sequence's output is then that of a call with it alone
            at the same split count.
        k_norm: a limit on the L2 norm of every key row, cached (e4m3 * descale) or new; 0: none known. A model with
            normed keys has one. A phase whose scores then cannot leave fp32's range runs without looking at its tiles'
            sums. A limit that is too small can overflow.
    """
    assert q_descale is None, "bf16 queries take no descale"
    new_kv = k_new is not None
    assert new_kv == (v_new is not None), "k_new and v_new go together"
    num_seqs = block_table.shape[0]
    if splits is None and seq_lens_host is not None and num_seqs > 1:
        lq, lkv = seq_lens_host
        if len(lq) != num_seqs or len(lkv) != num_seqs or sum(lq) > q.shape[0]:
            raise ValueError(f"seq_lens_host: {len(lq)} / {len(lkv)} lengths, {sum(lq)} tokens for {num_seqs} "
                             f"sequences and {q.shape[0]} query rows")
        per = plan_launches(lq, lkv, _cu_count(q.device.index))
        if per is not None:
            # q, out and the new K/V stay whole (tokens are addressed through cu_seqlens_q); V images keep the batched
            # layout (sequence i's view starts at tile i); the workspace is reused in stream order.
            if new_kv:
                n = v_image_bytes(q.shape[0], num_seqs)
                if v_image is None or v_image.numel() * v_image.element_size() < n:
                    v_image = torch.empty(n, dtype=torch.uint8, device=q.device)
                v_image = v_image.reshape(-1).view(torch.uint8)
            n = max(workspace_elems(1, t, s) for t, s in zip(lq, per))
            if n and (workspace is None or workspace.numel() < n):
                workspace = torch.empty(n, dtype=torch.float32, device=q.device)
            img = BLOCK_N * D * 2
            for i, s in enumerate(per):
                fp8kv_prefill(q, kv_cache, block_table[i:i + 1], cu_seqlens_q[i:i + 2], seq_lens[i:i + 1], lq[i],
                              lkv[i], out, q_descale, k_descale, v_descale, softmax_scale, k_new=k_new, v_new=v_new,
                              splits=s, workspace=workspace, v_image=None if v_image is None else v_image[i * img:],
                              k_norm=k_norm)
            return out
    if splits is None:
        splits = plan_splits(num_seqs, max_seqlen_q, max_seqlen_kv, _cu_count(q.device.index))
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
        workspace=workspace, k_norm=k_norm, stream=torch.cuda.current_stream(q.device), **extra)
    return out


def warm_up(device) -> None:
    """Compile every variant (per-sequence split counts, with and without bf16 new K/V) with one call each."""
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
    for s in PER_SEQUENCE_SPLITS:
        for new in (None, kn):
            fp8kv_prefill(q, kv, bt, cu, sl, lq, lq, out, None, one, one, D**-0.5, k_new=new, v_new=new, splits=s)
