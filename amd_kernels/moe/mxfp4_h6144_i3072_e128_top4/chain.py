# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routed MXFP4 H6144 I3072 E128 top-4 MoE block with MXFP8 shared expert.

Routed weights and scales use ROCm/aiter's ``shuffle_weight (16, 16)`` and ``e8m0_shuffle``
layouts (https://github.com/ROCm/aiter, ``aiter/ops/shuffle.py``, ``aiter/utility/fp4_utils.py``).
"""

from dataclasses import dataclass

import torch

from . import prefill
from .shared_expert import SharedWeights, shared_expert_forward

H, I, E, TOPK = 6144, 3072, 128, 4  # noqa: E741


@dataclass
class MoeWeights:
    """Router (FP32 [E, H]), correction bias (FP32 [E]), shuffled MXFP4 routed experts, and MXFP8 shared expert."""

    router_weight: torch.Tensor
    correction_bias: torch.Tensor
    w13_weight: torch.Tensor
    w13_weight_scale: torch.Tensor
    w2_weight: torch.Tensor
    w2_weight_scale: torch.Tensor
    _mx4_w13s_il: torch.Tensor
    routed_scaling_factor: float = 2.0
    shared_weights: SharedWeights | None = None

    @classmethod
    def from_row_major(
        cls,
        router_weight: torch.Tensor,
        correction_bias: torch.Tensor,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        shared: SharedWeights | None = None,
        routed_scaling_factor: float = 2.0,
    ):
        from aiter.ops.shuffle import shuffle_weight
        from aiter.utility.fp4_utils import e8m0_shuffle

        from .gemm1_prefill_h6144_i3072_persistent import interleave_w13_scales

        w13_sh = shuffle_weight(w13.view(torch.uint8), layout=(16, 16))
        s13_sh = e8m0_shuffle(w13_scale.view(torch.uint8).reshape(E * 2 * I, -1)).view(torch.uint8).view(E, 2 * I, -1)
        w2_sh = shuffle_weight(w2.view(torch.uint8), layout=(16, 16))
        s2_sh = e8m0_shuffle(w2_scale.view(torch.uint8).reshape(E * H, -1)).view(torch.uint8).view(E, H, -1)
        s13_il = interleave_w13_scales(s13_sh)
        del s13_sh
        return cls(
            router_weight=router_weight.float().contiguous(),
            correction_bias=correction_bias.float().contiguous(),
            w13_weight=w13_sh,
            w13_weight_scale=s13_il,
            w2_weight=w2_sh,
            w2_weight_scale=s2_sh,
            _mx4_w13s_il=s13_il,
            routed_scaling_factor=float(routed_scaling_factor),
            shared_weights=shared,
        )


def _route(x: torch.Tensor, w: MoeWeights) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.nn.functional.linear(x.float(), w.router_weight)
    scores = torch.sigmoid(logits)
    choice = scores + w.correction_bias
    topk_ids = torch.topk(choice, TOPK, dim=-1, sorted=True).indices
    chosen = torch.gather(scores, 1, topk_ids)
    topk_weights = (chosen / chosen.sum(dim=-1, keepdim=True)) * w.routed_scaling_factor
    return topk_weights.float().contiguous(), topk_ids.int().contiguous()


def mxfp4_moe(
    x: torch.Tensor, w: MoeWeights, *, return_partials: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """``sum_k w_k * expert_k(x) + shared(x)``, bf16 ``[M, H]``; with ``return_partials``, returns
    ``(routed_slots [M, 4, H], shared [M, H] | None)`` matching ``mxfp4_moe_common``."""
    n = x.shape[0]
    if n == 0:
        if return_partials:
            shared_empty = x.new_empty((0, H)) if w.shared_weights is not None else None
            return x.new_empty((0, TOPK, H)), shared_empty
        return x.new_empty((0, H))
    topk_weights, topk_ids = _route(x, w)
    routed = prefill.mxfp4_moe_prefill(x, w, topk_weights, topk_ids, 1.0, return_partials=return_partials)
    shared = shared_expert_forward(x, w.shared_weights) if w.shared_weights is not None else None
    if return_partials:
        return routed, shared
    return routed + shared if shared is not None else routed


_WARMED: set[tuple[int, bool]] = set()


def warm_up_mxfp4_moe(w: MoeWeights, *, partials: bool = False, workers=None) -> None:
    """Precompile the routed prefill variants (n_split 6 and 4) and shared expert GEMMs."""
    dev = w.w13_weight.device
    key = (dev.index or 0, bool(partials))
    if key in _WARMED:
        return
    with torch.inference_mode():
        for n in (32768, 8192, 64, 1):
            x = torch.zeros((n, H), dtype=torch.bfloat16, device=dev)
            mxfp4_moe(x, w, return_partials=partials)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    _WARMED.add(key)
