# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP8 routed experts: the fused expert-parallel MoE (``host._FUSED_EP``)."""

from .host import (mxfp8_expert_parallel, mxfp8_expert_parallel_blocker, mxfp8_expert_parallel_shapes,
                   mxfp8_fused_ep_expert_weights, prepare_mxfp8_expert_parallel)

__all__ = ["mxfp8_expert_parallel", "mxfp8_expert_parallel_blocker", "mxfp8_expert_parallel_shapes",
           "mxfp8_fused_ep_expert_weights", "prepare_mxfp8_expert_parallel"]
