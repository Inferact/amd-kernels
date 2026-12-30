# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The expert routing entry routes the Ergo shape to its package and declines other shapes, dtypes and row counts
(host metadata only)."""
from types import SimpleNamespace

import pytest
import torch

import amd_kernels.moe as moe
from amd_kernels.moe.expert_routing_common import host


def meta(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def test_blocker():
    w, b = meta(256, 8192), meta(256, dtype=torch.float32)
    assert moe.expert_routing_blocker(meta(72, 8192), w, b, 8) is None
    assert moe.expert_routing_blocker(meta(16384, 8192), w, b, 8) is None
    assert "faster" in moe.expert_routing_blocker(meta(512, 8192), w, b, 8)
    assert moe.expert_routing_blocker(meta(448, 8192), w, b, 8, sort=False) is None
    assert "faster" in moe.expert_routing_blocker(meta(1025, 8192), w, b, 8, sort=False)
    assert "no kernel" in moe.expert_routing_blocker(meta(72, 7168), meta(256, 7168), b, 8)
    assert "no kernel" in moe.expert_routing_blocker(meta(72, 8192), w, b, 6)
    assert "fp32" in moe.expert_routing_blocker(meta(72, 8192), w, meta(256), 8)
    assert moe.expert_routing_shapes() == frozenset({(8192, 256, 8), (6144, 256, 8)})


def test_blocker_of_the_all_experts_package():
    x, w, b = meta(64, 6144), meta(256, 6144), meta(256, dtype=torch.float32)
    assert moe.expert_routing_blocker(x, w, b, 8) is None
    assert "faster" in moe.expert_routing_blocker(meta(65, 6144), w, b, 8)
    assert moe.expert_routing_blocker(x, w, b, 8, sort=False) is None
    assert "faster" in moe.expert_routing_blocker(meta(65, 6144), w, b, 8, sort=False)
    assert "every expert" in moe.expert_routing_blocker(x, w, b, 8, expert_offset=32)
    assert "every expert" in moe.expert_routing_blocker(x, w, b, 8, expert_offset=32, sort=False)
    assert "every expert" in moe.prepare_expert_routing(w, b, 8, expert_offset=32)
    assert moe.expert_routing_blocker(x, w, b, 8, block_m=16) is None
    assert "8-row blocks" in moe.expert_routing_blocker(x, w, b, 8, block_m=8)
    assert "contiguous" in moe.expert_routing_blocker(meta(6144, 64).t(), w, b, 8)


@pytest.mark.parametrize("hidden", (6144, 8192))
def test_prepare_declines_a_gate_no_package_takes(hidden):
    """The reason comes before ``in_place`` permutes the caller's gate."""
    x, bias = torch.zeros(16, hidden, dtype=torch.bfloat16), torch.zeros(256)
    fp32, bf16 = torch.rand(256, hidden), torch.rand(256, hidden, dtype=torch.bfloat16)
    for w, b, reason in ((fp32, bias, "weight must be bf16"), (bf16, bias.bfloat16(), "bias must be fp32"),
                         (bf16, bias[:128], "fp32 [256]"), (bf16, None, "bias"), (bf16, bias.to("meta"), "device"),
                         (bf16, torch.zeros(512)[::2], "contiguous"), (bf16.t().contiguous().t(), bias, "contiguous")):
        before = w.clone()
        assert reason in moe.prepare_expert_routing(w, b, 8, in_place=True)
        assert reason in moe.expert_routing_blocker(x, w, b, 8)
        assert torch.equal(w, before)


def test_call_and_prepare(monkeypatch):
    calls = []
    pkg = SimpleNamespace(router_sigmoid_bias_top8_e256_h8192=lambda *a, **kw: calls.append((a, kw)) or "routing",
                          shuffle_weight=lambda w: "shuffled", shuffle_weight_=lambda w: "in place",
                          make_routing=lambda n, d: n)
    monkeypatch.setattr(host._ROUTES, "package", lambda key: pkg)
    w, b = meta(256, 8192), meta(256, dtype=torch.float32)
    assert moe.expert_routing(meta(7, 8192), w, b, 8, 2.828, expert_offset=32) == "routing"
    assert calls[-1][1] == {"expert_offset": 32}
    h = moe.prepare_expert_routing(w, b, 8, 2.828, expert_offset=64)
    assert h.weight == "shuffled" and moe.prepare_expert_routing(w, b, 8, in_place=True).weight == "in place"
    assert h(meta(7, 8192)) == "routing" and calls[-1][1] == {"expert_offset": 64, "out": None, "sort": True}
    h = moe.prepare_expert_routing(w, b, 8, 2.828, expert_offset=64, sort=False)
    assert h(meta(7, 8192)) == "routing" and calls[-1][1] == {"expert_offset": 64, "out": None, "sort": False}
    assert "no kernel" in moe.prepare_expert_routing(meta(384, 5120), meta(384, dtype=torch.float32), 6)
