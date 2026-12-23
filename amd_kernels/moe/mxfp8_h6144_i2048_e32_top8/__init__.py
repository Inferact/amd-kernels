# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""MXFP8 x MXFP8 routed MoE H6144 I2048 E32 top8 with an MXFP8 shared expert (GLM-5.4 EP8 rank block)."""

from .shared import SharedWeights, shared_expert_forward
from .chain import (MoeWeights, route, mxfp8_moe, mxfp8_moe_routed, mxfp8_moe_local,
                    warm_up_mxfp8_moe, unsupported_reason, WARM_UP_TOKENS)

__all__ = ["MoeWeights", "SharedWeights", "route", "mxfp8_moe", "mxfp8_moe_routed",
           "mxfp8_moe_local", "warm_up_mxfp8_moe", "unsupported_reason",
           "shared_expert_forward", "WARM_UP_TOKENS"]
