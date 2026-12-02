# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the fused expert-parallel MoE's capacity (``tm``), no GPU: the tile tiers per capacity, the
constructor's argument checks and the common entry's ``max_tokens`` validation. Needs torch and FlyDSL to import the
host (not a device)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("flydsl")

from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host  # noqa: E402
from amd_kernels.moe.mxfp4_experts_common import host as common  # noqa: E402


def test_default_capacity_tiers_are_unchanged():
    assert host.MAX_TOKENS == 1024 and host.ND == 128 and host.dispatch_table() == host.DISPATCH
    assert host.config_for(1024) == host.DISPATCH[-1][1] == host.config_for(1000, 1024)
    assert host.sized_tokens(1) == 2 and host.sized_tokens(100) == 200 and host.sized_tokens(10, 5000) == 1024


def test_large_capacity_adds_one_tier_with_the_last_tile():
    for tm in (2048, 16384):
        table = host.dispatch_table(tm)
        assert table[:-1] == host.DISPATCH and table[-1] == (tm, host.DISPATCH[-1][1])
        assert host.config_for(tm, tm) == host.DISPATCH[-1][1] == host.config_for(1025, tm)
        assert host.sized_tokens(10, 5000, tm) == min(5000, tm) and host.sized_tokens(10, 10**6, tm) == tm
    assert host.sized_tokens(100, None, 16384) == 200  # as at the default capacity


def test_capacity_limits():
    assert host.TM_MAX == 16384
    for tm in (1024, 2048, 16384):
        assert host.dispatch_nd(tm) == (128 if tm == 1024 else 256)
        host.validate(8, 63, tm)


def test_constructor_rejects_capacities_before_touching_a_device():
    with pytest.raises(AssertionError, match="validated maximum"):
        host.ExpertParallel(0, 8, None, None, epr=48, tm=host.TM_MAX + 16)
    with pytest.raises(AssertionError, match="multiple of 16"):
        host.ExpertParallel(0, 8, None, None, epr=48, tm=1000)


@pytest.mark.parametrize("tokens,epr,ok", [(1, 48, True), (1024, 48, True), (2048, 63, True), (16384, 49, True),
                                           (16384, 63, True), (0, 48, False), (16385, 48, False), (-5, 48, False)])
def test_common_entry_validates_max_tokens(tokens, epr, ok):
    reason = common.expert_parallel_blocker(0, 8, None, None, hidden=5120, inter=2304, top_k=6, experts_per_rank=epr,
                                            max_tokens=tokens)
    assert (reason is None) == ok, reason
    if not ok:
        assert "tokens per rank" in reason


def test_common_capacity_rounding():
    cap = lambda n: common._capacity(host, n)  # noqa: E731
    assert [cap(n) for n in (1, 1024, 1025, 2048, 5000, 16384)] == [1024, 1024, 1280, 2048, 5120, 16384]
