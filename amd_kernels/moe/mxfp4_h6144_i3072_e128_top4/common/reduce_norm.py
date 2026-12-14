# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Standalone fixed-order top-k MoE partial reduction."""

import torch

from .launch import _get_reduce_bf16, _run_compiled


def reduce_moe_partials(partials: torch.Tensor) -> torch.Tensor:
    """``[M, topk, H]`` bf16 -> ``[M, H]`` bf16 fixed-order sum."""
    m, topk, h = partials.shape
    out = torch.empty((m, h), device=partials.device, dtype=partials.dtype)
    _run_compiled(
        _get_reduce_bf16(h, topk),
        partials.view(-1),
        out.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return out
