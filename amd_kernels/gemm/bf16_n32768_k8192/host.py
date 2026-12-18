# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the TP8 lm_head shard GEMM: the load-time weight layout, the tile by M, the launch, the warm-up."""
import functools

import torch

from amd_kernels.warm_up import entry

from .kernel import compile_bf16_gemm_n32768_k8192, ring_depth
from .reference import K, N

MAX_M = 320
OUT_DTYPES = (torch.bfloat16, torch.float32)


def supports(w: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    """Whether ``w`` is the [32768, 8192] bf16 contiguous shard this GEMM takes; the GEMM has no bias."""
    return bias is None and tuple(w.shape) == (N, K) and w.dtype == torch.bfloat16 and w.is_contiguous()


def shuffle_weight(w: torch.Tensor) -> torch.Tensor:
    """The load-time layout [2048 groups, 128 K blocks, 16 rows, 64 K] of the [32768, 8192] shard, as [32768, 8192].

    Bit-exact (a permutation). The caller replaces the parameter with it once, before graph capture (one tensor
    serves the target and the draft lm_head), and every reader then calls the GEMM with ``shuffled=True``.
    """
    assert w.shape == (N, K) and w.dtype == torch.bfloat16
    return w.view(N // 16, 16, K // 64, 64).permute(0, 2, 1, 3).contiguous().view(N, K)


def shuffle_weight_(w: torch.Tensor) -> torch.Tensor:
    """shuffle_weight in place (the temporary is freed)."""
    ws = shuffle_weight(w)
    w.copy_(ws)
    del ws
    return w


def unshuffle_weight(ws: torch.Tensor) -> torch.Tensor:
    """The inverse of shuffle_weight (row-major [32768, 8192])."""
    assert ws.shape == (N, K) and ws.dtype == torch.bfloat16
    return ws.view(N // 16, K // 64, 16, 64).permute(0, 2, 1, 3).contiguous().view(N, K)


def tile_config(m: int) -> tuple:
    """(16-row fragments per wave, M split, vocabulary tiles, ring, N split, M tiles) for m rows: 8 waves, two M
    halves, one M tile (graph-replay sweep of the variants on MI355X: within 2 % of the best one at every served
    row count)."""
    mt = (m + 31) // 32
    return mt, 2, 256, min(3, ring_depth(256, mt, 2)), 4, 1


@functools.cache
def _kernel(cfg: tuple, shuf: bool, f32: bool):
    mt, ms, tiles, ring, ns, _ = cfg
    return compile_bf16_gemm_n32768_k8192(mt, int(shuf), ms, tiles, ring, ns, f32=int(f32))


def _run(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def _bf16_gemm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, *, shuffled: bool = False,
               out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """out [M, 32768] = x [M, 8192] bf16 @ W^T, fp32 accumulate, bf16 or fp32 (``out``'s dtype, else ``out_dtype``);
    W = w (row-major) or shuffle_weight's layout.

    Any M (launches of MAX_M rows). Deterministic, no atomic output adds, CUDA-graph safe (no host sync, no
    allocation when ``out`` is given). ``out`` may be a column slice of a wider row-major tensor (unit column stride;
    a bf16 row stride is even). The fp32 output is the bf16 output's sums before rounding.
    """
    assert x.ndim == 2 and x.shape[1] == K and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert w.shape == (N, K) and w.dtype == torch.bfloat16 and w.is_contiguous() and w.device == x.device
    m = x.shape[0]
    if out is None:
        out = torch.empty(m, N, dtype=out_dtype, device=x.device)
    assert out.shape == (m, N) and out.dtype in OUT_DTYPES and out.stride(1) == 1 and out.device == x.device
    if m > MAX_M:
        for i in range(0, m, MAX_M):
            _bf16_gemm(x[i:i + MAX_M], w, out[i:i + MAX_M], shuffled=shuffled)
        return out
    if m:
        ldy = (out.stride(0) if m > 1 else N) * out.element_size() // 4  # in the stores' 4-byte units
        assert m <= 1 or out.stride(0) * out.element_size() % 4 == 0
        cfg = tile_config(m)
        _run(_kernel(cfg, bool(shuffled), out.dtype == torch.float32), x.data_ptr(), w.data_ptr(), out.data_ptr(),
             m, cfg[5], ldy, torch.cuda.current_stream(x.device))
    return out


def _mode(x, w, out=None, *, shuffled=False, out_dtype=torch.bfloat16):
    return bool(shuffled), (out_dtype if out is None else out.dtype) == torch.float32


def _inputs(mode, n, x, w, out=None, *, shuffled=False, out_dtype=torch.bfloat16):
    shuf, f32 = mode
    return ((torch.zeros(n, K, dtype=torch.bfloat16, device=x.device), w),
            {"shuffled": shuf, "out_dtype": torch.float32 if f32 else torch.bfloat16})


WARMUP_ROWS = sorted({tile_config(m): m for m in range(MAX_M, 0, -1)}.values())

bf16_gemm_n32768_k8192 = entry("gemm/bf16_n32768_k8192", mode=_mode, sizes=lambda mode: WARMUP_ROWS,
                               inputs=_inputs)(_bf16_gemm)


def warmup_bf16_gemm_n32768_k8192(device: torch.device, shuffled: bool,
                                  out_dtype: torch.dtype = torch.bfloat16) -> None:
    """Compile every tile variant of one weight layout and output dtype, before graph capture."""
    w = torch.zeros(N, K, dtype=torch.bfloat16, device=device)
    x = torch.zeros(max(WARMUP_ROWS), K, dtype=torch.bfloat16, device=device)
    for m in WARMUP_ROWS:
        bf16_gemm_n32768_k8192(x[:m], w, shuffled=shuffled, out_dtype=out_dtype)
    torch.cuda.synchronize(device)
