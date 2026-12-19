# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP4 routed experts, H 8192 I 4096 E 32 top 8: grouped GEMM1 + ReLU² + MXFP8 quant, GEMM2, and a
deterministic slot combine with each expert's output RMSNorm and the route weights."""

from .host import ExpertWeights, mxfp4_experts, w2_shuffled_to_rows_

__all__ = ["ExpertWeights", "mxfp4_experts", "w2_shuffled_to_rows_"]
