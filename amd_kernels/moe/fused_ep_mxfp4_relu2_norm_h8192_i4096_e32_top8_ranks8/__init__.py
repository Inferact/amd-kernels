# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert-parallel MXFP8 x MXFP4 gate-only ReLU² experts (H 8192, I 4096, top 8) on 2 / 4 / 8 ranks: dispatch, GEMM1 +
ReLU² + MXFP8 quant, GEMM2, and a combine with each expert's output RMSNorm and the route weights, in one persistent
launch per rank."""

from .host import ExpertParallel, ExpertWeights

RESIDENT = 256  # 8 dies: each has its own work queue, and with fewer dies nothing runs the others' items

__all__ = ["RESIDENT", "ExpertParallel", "ExpertWeights"]
