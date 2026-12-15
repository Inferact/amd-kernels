# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of one TP rank's ReLU² MLP shard, hidden 8192: Ergo's shared expert (intermediate 8192 / 8 = 1024)
and its layer-0 dense FFN (32768 / 8 = 4096).

``w1`` [I, 8192] bf16 (up), ``w2`` [8192, I] bf16 (down). ``relu2_mlp_reference(x, w1, w2)``: ``up = bf16(x w1^T)``
from the fp64 product (the stock bf16 GEMM output), ``act = bf16(relu(up)^2)`` (the square of the bf16 value rounded
once, as ``relu_().square_()``), ``out = bf16(act w2^T)`` from the fp64 product: the rank's partial result, which the
caller all-reduces. The kernel accumulates in fp32 (K ascending within a wave, waves and splits summed in a fixed
order): per-row cosine >= 0.99999 and relative L2 <= 1e-3 against the reference for ``out``; ``act`` matches except
where the fp32 sum and the fp64 product round ``up`` to neighbouring bf16 values; deterministic bits.
"""
import torch

HIDDEN = 8192
INTERS = (1024, 4096)


def relu2_mlp_reference(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(act [rows, I] bf16, out [rows, 8192] bf16)."""
    up = (x.double() @ w1.double().t()).bfloat16()
    act = up.float().relu().square().bfloat16()
    return act, (act.double() @ w2.double().t()).bfloat16()
