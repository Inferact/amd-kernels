# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Router of a 384-expert MoE layer: bf16 gate GEMM, sqrt-softplus score, biased top-6, in FlyDSL (gfx950)."""

from .host import EPLB, router_topk, shuffle_gate, warmup_router_topk
from .reference import eplb_place_reference, logits_reference, router_topk_reference, score_reference, topk_reference

__all__ = ["EPLB", "eplb_place_reference", "logits_reference", "router_topk", "router_topk_reference",
           "score_reference", "shuffle_gate", "topk_reference", "warmup_router_topk"]
