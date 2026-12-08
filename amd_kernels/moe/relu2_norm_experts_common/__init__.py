# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gate-only ReLU² MXFP4 routed experts with per-expert output RMSNorm (``host._ROUTES``)."""

from .host import (prepare_relu2_norm_expert_weights, relu2_norm_expert_weights, relu2_norm_experts,
                   relu2_norm_experts_blocker, relu2_norm_experts_shapes)

__all__ = ["prepare_relu2_norm_expert_weights", "relu2_norm_expert_weights", "relu2_norm_experts",
           "relu2_norm_experts_blocker", "relu2_norm_experts_shapes"]
