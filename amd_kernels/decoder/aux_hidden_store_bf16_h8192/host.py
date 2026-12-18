# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache and entry of the aux hidden-state store."""
import torch
from amd_kernels.warm_up import entry

from .kernel import H, compile_aux_hidden_store

# (rows per workgroup, cache modifier) by row count; measured: benchmarks/decoder/aux_hidden_store_bf16_h8192
CONFIGS = ((0, (1, 0)), (256, (2, 0)), (1024, (1, 2)))


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def config_for(m):
    return [c for lo, c in CONFIGS if m >= lo][-1]


def _aux_hidden_store(src, dst, config=None):
    m = src.shape[0]
    assert src.shape == (m, H) and src.dtype == torch.float32 and src.is_contiguous()
    assert dst.shape == (m, H) and dst.dtype == torch.bfloat16 and dst.stride(1) == 1 and dst.stride(0) >= H
    assert dst.data_ptr() % 16 == 0 and dst.stride(0) % 8 == 0
    if m:
        _run_compiled(compile_aux_hidden_store(*(config or config_for(m))), m, src.data_ptr(), dst.data_ptr(), dst.stride(0),
                      torch.cuda.current_stream())
    return dst


aux_hidden_store = entry("decoder/aux_hidden_store_bf16_h8192", mode=lambda src, dst, **kw: kw.get("config"),
                         sizes=lambda mode: tuple(max(1, lo) for lo, _ in CONFIGS),
                         inputs=lambda mode, n, src, dst, **kw: ((torch.zeros(n, H, device=src.device),
                                                                  torch.empty(n, H, dtype=torch.bfloat16,
                                                                              device=src.device)), kw))(_aux_hidden_store)
aux_hidden_store.__doc__ = """``dst = bf16(src)`` for the fp32 residual ``src`` ``[m, 8192]`` and a ``[m, 8192]`` bf16
column slice ``dst`` of a wider buffer (unit column stride, 16 B aligned), one launch (``reference.py``). CUDA-graph
safe."""


def warmup_aux_hidden_store(device=None) -> None:
    """Compile every row-count config before graph capture."""
    for lo, _ in CONFIGS:
        m = max(1, lo)
        _aux_hidden_store(torch.zeros(m, H, device=device or "cuda"),
                          torch.empty(m, H, dtype=torch.bfloat16, device=device or "cuda"))
