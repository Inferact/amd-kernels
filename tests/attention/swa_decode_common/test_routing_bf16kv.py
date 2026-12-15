# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Routing and reasons of the bf16-KV sliding-window entry on the host (meta tensors, no GPU)."""

import inspect

import pytest
import torch

from amd_kernels import routes
from amd_kernels.attention import swa_decode_common as E
from amd_kernels.attention.swa_decode_common import decode_bf16kv

BF, I32 = torch.bfloat16, torch.int32


def t(*shape, dtype=BF):
    return torch.empty(*shape, dtype=dtype, device="meta")


def args(nq=8, nkv=1, reqs=4, ql=7, page=32, window=512, dtype=BF):
    rows = reqs * ql
    return {
        "q": t(rows, nq, 128), "kv_cache": t(10, nkv, page, 256, dtype=dtype), "block_table": t(reqs, 8, dtype=I32),
        "seq_lens": t(reqs, dtype=I32), "query_start_loc": t(reqs + 1, dtype=I32), "max_query_len": ql,
        "sm_scale": 0.088, "window": window, "causal": True,
    }  # fmt: skip


@pytest.fixture
def gfx950(monkeypatch):
    monkeypatch.setattr(routes, "available", lambda: True)


def test_signature_and_shapes():
    assert list(inspect.signature(E.swa_decode_bf16kv_blocker).parameters) == \
        list(inspect.signature(E.swa_decode_bf16kv).parameters)
    assert E.swa_decode_bf16kv_shapes() == {(128, 8)}


def test_served(gfx950):
    for ql in (1, 7, 8, 9):
        assert E.swa_decode_bf16kv_blocker(**args(ql=ql)) is None
    assert E.swa_decode_bf16kv_blocker(**args(nq=16, nkv=2, page=64)) is None
    assert E.swa_decode_bf16kv_layer_blocker(128, 8, 1, 512) is None


@pytest.mark.parametrize("kw,needle", [
    ({"nq": 16}, "no kernel"), ({"ql": 10}, "max_query_len"), ({"window": 4096}, "window"),
    ({"page": 16}, "KV cache"), ({"dtype": torch.float8_e4m3fn}, "KV cache"),
])
def test_declines(gfx950, kw, needle):
    reason = E.swa_decode_bf16kv_blocker(**args(**kw))
    assert reason is not None and needle in reason, reason
    assert decode_bf16kv._ROUTES.op in reason


def test_layer_declines():
    assert "window" in E.swa_decode_bf16kv_layer_blocker(128, 8, 1, 4096)
    assert E.swa_decode_bf16kv_layer_blocker(64, 8, 1, 512) is not None
