# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, split choice and launch of the paged FP8-KV prefill attention.

The split-K makespan model (``plan_splits``) follows the one of AITER's gfx950 FlyDSL fp8 flash-attention wrapper.
"""

import functools

import torch

from .op_combine import dualwave_splitk_workspace_elems

H, HKV, D, PAGE = 8, 1, 128, 32
BLOCK_M, BLOCK_N = 256, 64
SPLITS = (1, 2, 4, 8)
# Past this KV length the extra P headroom outweighs the ~0.3% it costs (lazy-rescale threshold, log2 units).
LONG_KV = 4096
_FIXED_TILES = 10.4  # per-workgroup fixed cost in KV-tile units
_SPLIT_MARGIN = 0.85
_MIN_TILES_PER_SPLIT = 16


@functools.cache
def _module(splits: int, threshold: float):
    from .kernel import build_flash_attn_dualwave_swp_fp8_module

    return build_flash_attn_dualwave_swp_fp8_module(
        num_heads=H, head_dim=D, causal=True, num_kv_heads=HKV, rescale_threshold=threshold,
        num_kv_splits=splits, block_m=BLOCK_M,
    )


@functools.cache
def _cu_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def plan_splits(num_seqs: int, max_seqlen_q: int, max_seqlen_kv: int, cus: int = 256) -> int:
    """KV splits per (sequence, q-block, head): minimise rounds(s) * (fixed + tiles / s) over ``SPLITS``."""
    wgs = H * -(-max_seqlen_q // BLOCK_M) * num_seqs
    tiles = -(-max_seqlen_kv // BLOCK_N)

    def makespan(s):
        return -(-wgs * s // cus) * (_FIXED_TILES + -(-tiles // s))

    usable = [s for s in SPLITS if s == 1 or tiles // s >= _MIN_TILES_PER_SPLIT]
    best = min(usable, key=makespan)
    return best if best == 1 or makespan(best) <= _SPLIT_MARGIN * makespan(1) else 1


def _threshold(max_seqlen_kv: int) -> float:
    return 6.0 if max_seqlen_kv <= LONG_KV else 4.0


def workspace_elems(num_seqs: int, max_seqlen_q: int, splits: int) -> int:
    return dualwave_splitk_workspace_elems(num_seqs, H, max_seqlen_q, splits, head_dim=D) if splits > 1 else 0


def fp8kv_prefill(q, kv_cache, block_table, cu_seqlens_q, seq_lens, max_seqlen_q: int, max_seqlen_kv: int,
                  out, q_descale, k_descale, v_descale, softmax_scale: float, *, splits: int | None = None,
                  workspace=None, seq_lens_host=None):
    """Causal prefill attention of new tokens over their sequence's whole paged FP8 cache (prefix + themselves).

    Args:
        q: ``[T, 8, 128]`` e4m3 queries of every sequence, packed (``cu_seqlens_q``).
        kv_cache: the layer's cache ``[pages, 1, 32, 256]`` (per token K then V, e4m3 or uint8); any page stride.
        block_table: ``[seqs, max_pages]`` int32. seq_lens: ``[seqs]`` int32 KV length (prefix + new tokens).
        max_seqlen_q / max_seqlen_kv: host bounds of the batch (grid and split choice).
        out: ``[T, 8, 128]`` bf16.
        q_descale / k_descale / v_descale: fp32 ``[1]`` tensors.
        seq_lens_host: host lengths, as the entry passes them; this kernel plans one launch over the batch.
    """
    num_seqs = block_table.shape[0]
    if splits is None:
        splits = plan_splits(num_seqs, max_seqlen_q, max_seqlen_kv, _cu_count(q.device.index))
    mod = _module(splits, _threshold(max_seqlen_kv))
    if splits > 1:
        n = workspace_elems(num_seqs, max_seqlen_q, splits)
        if workspace is None or workspace.numel() < n:
            workspace = torch.empty(n, dtype=torch.float32, device=q.device)
    # the kernel reads the cache base and page stride only: a one-page view keeps the C-ABI shapes small
    base = kv_cache[:1].reshape(-1)
    mod(q.reshape(-1), base, block_table, out.reshape(-1), num_seqs, max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q, seq_lens_kv=seq_lens, page_stride=kv_cache.stride(0) * kv_cache.element_size(),
        softmax_scale=softmax_scale, q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
        workspace=workspace, stream=torch.cuda.current_stream(q.device))
    return out


def warm_up(device) -> None:
    """Compile every variant (split counts x rescale thresholds) with one call each."""
    dev = torch.device(device)
    # One block-table entry per page of the 512-token warm-up sequence: the calls read every page of it.
    kv = torch.zeros(512 // PAGE, 1, PAGE, 2 * D, dtype=torch.uint8, device=dev)
    bt = torch.arange(512 // PAGE, dtype=torch.int32, device=dev).view(1, -1)
    one = torch.ones(1, dtype=torch.float32, device=dev)
    for thr_kv in (LONG_KV, LONG_KV + 1):
        for s in SPLITS:
            lq = 512
            q = torch.zeros(lq, H, D, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
            cu = torch.tensor([0, lq], dtype=torch.int32, device=dev)
            sl = torch.tensor([lq], dtype=torch.int32, device=dev)
            out = torch.empty(lq, H, D, dtype=torch.bfloat16, device=dev)
            fp8kv_prefill(q, kv, bt, cu, sl, lq, thr_kv, out, one, one, one, D**-0.5, splits=s)
