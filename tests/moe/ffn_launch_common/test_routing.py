# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The FFN launch entry: which calls it takes and why it declines the others. Host metadata only: no GPU."""
import inspect
from types import SimpleNamespace

import pytest
import torch

from amd_kernels import moe, routes
from amd_kernels.moe.ffn_launch_common import host as entry

KEY = {"hidden": 6144, "intermediate": 256, "experts": 256, "top_k": 8}
BF, F8, U8 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8


def meta(*shape, dtype=BF):
    return torch.empty(shape, dtype=dtype, device="meta")


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: True)
    size = SimpleNamespace(n=8)
    monkeypatch.setattr(entry.dist, "get_world_size", lambda group: size.n)
    gpu = SimpleNamespace(gcnArchName="gfx950", multi_processor_count=256)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    size.gpu = gpu
    return size


@pytest.fixture
def state():
    from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import FfnState

    return object.__new__(FfnState)


def weights():
    from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import FfnWeights

    return FfnWeights(*[None] * 6)


def test_state_routes_by_shape_and_world(world):
    assert moe.ffn_launch_shapes() == {(6144, 256, 256, 8, 8)}
    assert moe.ffn_launch_state_blocker("cuda", None, 0, **KEY) is None
    world.gpu.multi_processor_count = 128
    assert "128 compute units (needs 256)" in moe.prepare_ffn_launch_state("cuda", None, 0, **KEY)
    assert "experts=128" in moe.prepare_ffn_launch_state("cuda", None, 0, **{**KEY, "experts": 128})
    world.n = 4
    assert "world=4" in moe.ffn_launch_state_blocker("cuda", None, 0, **KEY)


def test_off_gfx950(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: False)
    assert "needs gfx950" in moe.prepare_ffn_launch_state("cuda", None, 0, **KEY)


def test_weights_are_checked(state, monkeypatch):
    from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import host

    device = SimpleNamespace(gcnArchName="gfx950", multi_processor_count=host.BLOCKS)
    monkeypatch.setattr(host.torch.cuda, "get_device_properties", lambda d: device)
    w = dict(w_gate=meta(256, 6144), bias=meta(256, dtype=torch.float32), w13=meta(256, 512, 6144, dtype=F8),
             w13s=meta(256, 512, 192, dtype=U8), w2=meta(256, 6144, 256, dtype=F8), w2s=meta(256, 6144, 8, dtype=U8),
             shared=(meta(512, 6144, dtype=F8), meta(512, 192, dtype=U8), meta(6144, 256, dtype=F8),
                     meta(6144, 8, dtype=U8)), post_norm=meta(6144))
    blocker = moe.ffn_launch_weights_blocker
    assert blocker(state, **w) is None
    assert "w_gate" in moe.prepare_ffn_launch_weights(state, **{**w, "w_gate": meta(256, 6144, dtype=torch.float32)})
    assert "shared[2]" in blocker(state, **{**w, "shared": (*w["shared"][:2], meta(6144, 512, dtype=F8), None)})
    assert "w_gate" in blocker(state, **{**w, "w_gate": meta(6144, 256)})
    for bias in (torch.zeros(256), None):  # on another device, or missing
        assert "bias" in blocker(state, **{**w, "bias": bias})
    assert "1-byte" in blocker(state, **{**w, "w13": meta(256, 512, 6144)})
    assert "shared[0]" in blocker(state, **{**w, "shared": (meta(6144, 512, dtype=F8), *w["shared"][1:])})
    assert "3 tensors" in blocker(state, **{**w, "shared": w["shared"][:3]})
    assert "post_norm" in blocker(state, **{**w, "post_norm": meta(6144, dtype=torch.float32)})
    assert "shared expert" in blocker(state, **{**w, "shared": None})
    assert "clamp 7.0" in moe.prepare_ffn_launch_weights(state, **w, clamp_limit=7.0)
    device.multi_processor_count = 224
    assert "224 compute units" in blocker(state, **w)


def test_launch_declines(state):
    x, r, w = meta(16, 6144), meta(16, 6144), weights()
    blocker = lambda *a, slot=0, **k: moe.ffn_launch_blocker(*a, slot=slot, **k)  # noqa: E731
    assert blocker(state, w, x, r, out=meta(16, 6144)) is None
    assert "1..16 rows" in blocker(state, w, meta(17, 6144), meta(17, 6144))
    assert "attn_partial" in blocker(state, w, meta(8, 6144), r)
    assert "out must not be an input" in blocker(state, w, x, r, out=r)
    assert "slot 256" in blocker(state, w, x, r, slot=256)
    assert "ffn_launch_weights" in blocker(state, None, x, r)
    assert "no kernel for a SimpleNamespace" in blocker(SimpleNamespace(), w, x, r)
    with pytest.raises(ValueError, match="1..16 rows"):
        moe.ffn_launch(state, w, meta(17, 6144), meta(17, 6144), slot=0)


@pytest.mark.parametrize("op", ("ffn_launch", "ffn_launch_state", "ffn_launch_weights"))
def test_blockers_take_the_op_arguments(op):
    args = lambda f: list(inspect.signature(f).parameters.values())  # noqa: E731
    assert args(getattr(moe, op)) == args(getattr(moe, op + "_blocker"))
