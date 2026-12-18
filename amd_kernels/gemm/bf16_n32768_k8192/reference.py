# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract: y = x @ w^T for bf16 x [M, 8192] and the bf16 lm_head vocabulary shard w [32768, 8192].

The product of the bf16 operands in fp64, rounded once to bf16. The kernel accumulates in fp32 in ascending K (one
wave's MFMA chain per output), so it differs from the reference (and from hipBLASLt) only in the sum order: per row
cosine >= 0.99999 and relative L2 <= 1e-3, deterministic bits, a row's bits independent of M and of the tile variant.
The fp32 output holds the same sums unrounded: relative L2 <= 1e-5 against the fp64 product.
"""
import torch

N, K = 32768, 8192


def bf16_gemm_n32768_k8192_reference(x: torch.Tensor, w: torch.Tensor,
                                     out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return (x.double() @ w.double().t()).to(out_dtype)
