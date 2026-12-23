# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Served row counts including padding rows, determinism and CUDA graph replay."""

import pytest
import torch

from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import mxfp8_moe

from .workload import H, make_activation, make_weights, replay_check, require_gfx950

SERVED = (1, 3, 5, 8, 15, 16, 17, 32, 33, 63, 64, 65, 96, 127, 128, 129, 191, 256, 257, 320, 321,
          385, 448, 449, 512, 577, 640, 641, 769, 1024, 2049, 4096, 8192)


@pytest.fixture(scope="module")
def weights():
    require_gfx950()
    return make_weights()[1]


@pytest.mark.parametrize("m", SERVED)
def test_served_rows_finite_and_deterministic(weights, m):
    x = make_activation(m, seed=m)
    a = mxfp8_moe(x, weights)
    b = mxfp8_moe(x, weights)
    assert tuple(a.shape) == (m, H) and a.dtype == torch.bfloat16
    assert torch.isfinite(a).all()
    assert torch.equal(a, b)


@pytest.mark.parametrize("m", [1, 8, 64, 129, 257, 321, 641, 2048])
def test_graph_replay(weights, m):
    x = make_activation(m, seed=100 + m)
    eager, replayed = replay_check(lambda: [mxfp8_moe(x, weights)])
    assert torch.equal(eager[0], replayed[0])
    eager, replayed = replay_check(lambda: list(mxfp8_moe(x, weights, return_partials=True)))
    assert all(torch.equal(a, b) for a, b in zip(eager, replayed))
