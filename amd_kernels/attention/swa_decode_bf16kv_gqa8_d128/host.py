# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache, launch plan and entry of the bf16-KV sliding-window verify attention."""

import functools

import numpy as np
import torch
from amd_kernels.warm_up import entry

from . import MAX_QL, MAX_WINDOW
from . import kernel as _kernel
from .device import initialize_xcd_topology

# split partials: (request, KV head, column group) x split x tile rows of PART_U x 64 x 16 bytes; tickets per group
MAX_PART_ROWS = 4096


def _run_compiled(exe, *args):
    """First call compiles and runs (``flyc.compile``); later calls dispatch the cached CompiledFunction."""
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


@functools.cache
def _get_kernel(ql, splits, window, causal, block_size, cg, waves, xcds, timing=0):
    return _kernel.compile_swa_decode_bf16kv(ql, splits, window, causal, block_size, cg, waves, xcds, timing)


@functools.cache
def _buffers(device):
    part = torch.empty(MAX_PART_ROWS * _kernel.PART_U * 64 * 4, dtype=torch.float32, device=device)
    return part, torch.zeros(MAX_PART_ROWS, dtype=torch.int32, device=device)


def plan(num_reqs: int) -> tuple[int, int, int]:
    """(splits, column tiles per workgroup, waves) of a launch: graph-timed on MI355X, 7 and 9 rows, window 512,
    1..32 requests (benchmarks/attention/swa_decode_bf16kv_gqa8_d128/benchmark_decode.py times each plan)."""
    if num_reqs <= 12:
        return 3, 1, 3
    if num_reqs <= 20:
        return 2, 1, 3
    return 2, 2, 3


def _swa_decode_bf16kv(q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal,
                       output=None, *, splits=None, cg=None, waves=None, xcd_count=None, timing=0):
    rows, num_heads, head_dim = q.shape
    num_reqs = seq_lens.shape[0]
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device) if output is None else output
    if rows == 0 or num_reqs == 0:
        return output
    assert head_dim == _kernel.D and q.dtype == torch.bfloat16 and q.stride(2) == 1 and q.stride(1) == head_dim
    assert output.shape == q.shape and output.dtype == torch.bfloat16 and output.is_contiguous()
    num_kv_heads, block_size = kv_cache.shape[1], kv_cache.shape[2]
    assert kv_cache.dtype == torch.bfloat16 and kv_cache.shape[3] == _kernel.TOK_E
    assert kv_cache.stride(3) == 1 and kv_cache.stride(2) == _kernel.TOK_E and block_size % _kernel.CH == 0
    assert num_heads == _kernel.HG * num_kv_heads and 1 <= max_query_len <= MAX_QL and 0 < window <= MAX_WINDOW
    for t in (block_table, seq_lens, query_start_loc):
        assert t.dtype == torch.int32 and t.stride(-1) == 1
    ps, pc, pw = plan(num_reqs)
    splits = ps if splits is None else splits
    cg = pc if cg is None else cg
    waves = pw if waves is None else waves
    if xcd_count is None:
        xcd_count = initialize_xcd_topology()
    xcds = xcd_count if xcd_count and xcd_count > 1 else 0
    nt = (max_query_len * _kernel.HG + 15) // 16
    ncg = (nt + cg - 1) // cg
    group = xcds if xcds else 1
    grid_groups = -(-(num_reqs * ncg) // group) * group
    assert splits == 1 or grid_groups * num_kv_heads * splits * cg <= MAX_PART_ROWS
    part, cnt = _buffers(q.device)
    c = float(np.float32(sm_scale) * np.float32(_kernel.LOG2E))
    exe = _get_kernel(max_query_len, splits, window, causal, block_size, cg, waves, xcds, timing)
    _run_compiled(exe, q.data_ptr(), kv_cache.data_ptr(), block_table.data_ptr(), seq_lens.data_ptr(),
                  query_start_loc.data_ptr(), output.data_ptr(), part.data_ptr(), cnt.data_ptr(), part.numel() * 4,
                  num_reqs, rows, num_heads, num_kv_heads, block_table.stride(0), kv_cache.stride(0) * 2,
                  kv_cache.stride(1) * 2, c, q.stride(0), grid_groups * splits, torch.cuda.current_stream(q.device))
    return output


def _mode(q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal, *a, **kw):
    return (max_query_len, window, bool(causal), kv_cache.shape[1], kv_cache.shape[2], q.shape[1])


def _sizes(mode):
    """One request count per launch plan."""
    return (1, 13, 21)


def _inputs(mode, n, q, kv_cache, block_table, seq_lens, query_start_loc, max_query_len, sm_scale, window, causal,
            *a, **kw):
    ql, _, _, hkv, page, heads = mode
    dev = q.device
    i32 = dict(dtype=torch.int32, device=dev)
    return (torch.zeros((n * ql, heads, _kernel.D), dtype=torch.bfloat16, device=dev),
            torch.zeros((1, hkv, page, _kernel.TOK_E), dtype=torch.bfloat16, device=dev), torch.zeros((n, 1), **i32),
            torch.zeros(n, **i32), torch.zeros(n + 1, **i32), ql, sm_scale, window, causal), {}


swa_decode_bf16kv = entry("attention/swa_decode_bf16kv_gqa8_d128", mode=_mode, sizes=_sizes, inputs=_inputs)(
    _swa_decode_bf16kv)
swa_decode_bf16kv.__doc__ = """Sliding-window attention of each request's last rows (``reference.py``): ``q``
[rows, 8 Hkv, 128] bf16 (any row stride: the q columns of a fused qkv), ``output`` the same shape contiguous, ``kv_cache`` [pages, Hkv, page, 256] bf16 (K then V per token, page a multiple
of 32), int32 ``block_table`` [reqs, blocks], ``seq_lens`` [reqs], ``query_start_loc`` [reqs + 1], at most 9 rows per
request, window <= 512. Returns ``output`` (allocated when None). CUDA-graph safe; deterministic."""


def layer_blocker(head_dim: int, num_heads: int, num_kv_heads: int, window: int | None) -> str | None:
    """Why a sliding-window layer (this rank's heads) does not fit the kernel (None: it fits)."""
    if head_dim != _kernel.D:
        return f"head_dim {head_dim}"
    if not num_kv_heads or num_heads != _kernel.HG * num_kv_heads:
        return f"{num_heads} query / {num_kv_heads} KV heads"
    if window is None or not 0 < window <= MAX_WINDOW:
        return f"window {window}"
    return None
