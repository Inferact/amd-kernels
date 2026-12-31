# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""AITER's MXFP8 preshuffle gives the kernel layouts byte for byte, so ``mxfp8_fused_ep_expert_weights(shuffled=True)``
uses its tensors as they are (no GPU needed)."""

import pytest
import torch
from amd_kernels.moe import mxfp8_fused_ep_expert_weights
from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import reference as ref

from . import workload as wl

FIELDS = ("w13", "w13_scale", "w2", "w2_scale")


def test_aiter_preshuffle_is_the_kernel_layout():
    shuffle = pytest.importorskip("aiter.ops.shuffle")
    n = 2
    w13, w13_s, w2, w2_s = raw = wl.make_experts(0, "cpu", n)
    aiter = (
        shuffle.shuffle_weight(w13.view(torch.float8_e4m3fn), is_guinterleave=True, gate_up=True),
        shuffle.shuffle_scale(w13_s.reshape(-1, ref.H // 32), n, is_guinterleave=True, gate_up=True),
        shuffle.shuffle_weight(w2.view(torch.float8_e4m3fn), is_guinterleave=True, gate_up=False),
        shuffle.shuffle_scale(w2_s.reshape(-1, ref.I // 32)),
    )
    layouts = (ref.w13_layout(w13), ref.w13_scale_layout(w13_s), ref.w2_layout(w2), ref.w2_scale_layout(w2_s))
    kw = dict(world=8, top_k=ref.TOPK)
    shuffled = mxfp8_fused_ep_expert_weights(*aiter, **kw, shuffled=True)
    row_major = mxfp8_fused_ep_expert_weights(*raw, **kw)
    for name, src, want in zip(FIELDS, aiter, layouts):
        got = getattr(shuffled, name)
        assert got.dtype == torch.uint8 and got.data_ptr() == src.data_ptr(), name
        assert torch.equal(got.reshape(-1), want.reshape(-1)), name
        assert torch.equal(getattr(row_major, name).reshape(-1), want.reshape(-1)), name
