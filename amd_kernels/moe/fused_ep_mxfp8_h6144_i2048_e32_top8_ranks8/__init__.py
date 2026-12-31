# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel MXFP8 x MXFP8 routed experts (GLM-5.4: H 6144, I 2048, 32 local experts, top 8) on 2 / 4 / 8 ranks:
dispatch, GEMM1 + SwiGLU + MXFP8 quant, GEMM2 + route weights and combine in one persistent launch per rank, with an
optional MXFP8 shared expert in the same launch."""

from .host import ExpertParallel, ExpertWeights

__all__ = ["ExpertParallel", "ExpertWeights"]
