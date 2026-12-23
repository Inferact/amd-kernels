# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP4 routed MoE H6144 I2048 E32 top8 with an MXFP8 shared expert (GLM-5.4 EP8 rank block)."""

from .shared import SharedWeights, shared_expert_forward
from .chain import MoeWeights, route, mxfp4_moe, mxfp4_moe_routed, warm_up_mxfp4_moe, unsupported_reason, WARM_UP_TOKENS

__all__ = ["MoeWeights", "SharedWeights", "route", "mxfp4_moe", "mxfp4_moe_routed", "warm_up_mxfp4_moe",
           "unsupported_reason", "shared_expert_forward", "WARM_UP_TOKENS"]
