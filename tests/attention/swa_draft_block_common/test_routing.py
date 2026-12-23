# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routing and reasons of the draft-block sliding-window entry on the host (meta tensors, no GPU)."""

import inspect

import pytest
import torch

from amd_kernels import routes
from amd_kernels.attention import swa_draft_block_common as E
from amd_kernels.attention.swa_draft_block_common import host
from amd_kernels.routes import Rows

BF, I32 = torch.bfloat16, torch.int32
SHAPES = [(8, 1, 128), (16, 2, 128)]


def t(*shape, dtype=BF):
    return torch.empty(*shape, dtype=dtype, device="meta")


def args(heads=8, kv_heads=1, reqs=4, ql=8, page=32, window=32768, dtype=BF, rows=None, d=128):
    rows = reqs * ql if rows is None else rows
    return {
        "q": t(rows, heads, d), "kv_cache": t(10, kv_heads, page, 2 * d, dtype=dtype),
        "block_table": t(reqs, 8, dtype=I32), "seq_lens": t(reqs, dtype=I32), "ql": ql, "sm_scale": 0.088,
        "window": window, "causal": True, "output": t(rows, heads, d),
    }  # fmt: skip


@pytest.fixture
def gfx950(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: True)


def test_signature_and_shapes():
    assert list(inspect.signature(E.swa_draft_block_bf16kv_blocker).parameters) == \
        list(inspect.signature(E.swa_draft_block_bf16kv).parameters)
    assert E.swa_draft_block_bf16kv_shapes() == set(SHAPES)


@pytest.mark.parametrize("heads,kv_heads,_d", SHAPES)
def test_served(gfx950, heads, kv_heads, _d):
    for ql in (1, 2, 5, 6, 7, 8):
        for reqs in (1, 32, 256):
            assert E.swa_draft_block_bf16kv_blocker(**args(heads, kv_heads, reqs=reqs, ql=ql, page=64)) is None
    for ql in (3, 4):
        reason = E.swa_draft_block_bf16kv_blocker(**args(heads, kv_heads, ql=ql))
        assert (reason is None) == (heads == 16), reason
    a = args(heads, kv_heads)
    a["block_table"] = t(64, 8, dtype=I32)  # the step's rows of a larger table
    assert E.swa_draft_block_bf16kv_blocker(**a) is None


@pytest.mark.parametrize("heads,kv_heads,_d", SHAPES)
def test_strides(gfx950, heads, kv_heads, _d):
    """Any page and KV-head stride with packed tokens; a token-major cache (KV heads inside a token) is declined."""
    a = args(heads, kv_heads)
    a["kv_cache"] = t(kv_heads, 10, 32, 256).transpose(0, 1)
    assert E.swa_draft_block_bf16kv_blocker(**a) is None
    a["kv_cache"] = t(10, 32, kv_heads, 256).transpose(1, 2)
    reason = E.swa_draft_block_bf16kv_blocker(**a)
    assert (reason is None) == (kv_heads == 1), reason
    assert reason is None or "KV cache" in reason


@pytest.mark.parametrize("kw,needle", [
    ({"heads": 32, "kv_heads": 4}, "no kernel"), ({"heads": 16}, "no kernel"), ({"kv_heads": 2}, "no kernel"),
    ({"d": 64}, "no kernel"), ({"ql": 9}, "requests of 9"), ({"rows": 30}, "30 rows"), ({"reqs": 257}, "257 requests"),
    ({"window": 32769}, "window"), ({"window": 512}, "window"), ({"page": 16}, "KV cache"),
    ({"dtype": torch.float8_e4m3fn}, "KV cache"),
])
def test_declines(gfx950, kw, needle):
    reason = E.swa_draft_block_bf16kv_blocker(**args(**kw))
    assert reason is not None and needle in reason, reason
    assert host._ROUTES.op in reason


def test_rows_decline(gfx950, monkeypatch):
    assert set(host._ROWS) == set(SHAPES)
    monkeypatch.setitem(host._ROWS, (16, 2, 128), Rows((1, 16)))
    assert E.swa_draft_block_bf16kv_blocker(**args(16, 2, reqs=16)) is None
    assert "served path is faster" in E.swa_draft_block_bf16kv_blocker(**args(16, 2, reqs=17))
    assert E.swa_draft_block_bf16kv_blocker(**args(8, 1, reqs=17)) is None


def test_host_only_declines():
    if routes.available():
        pytest.skip("host only")
    assert "gfx950" in E.swa_draft_block_bf16kv_blocker(**args())
