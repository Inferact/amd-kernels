# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The entry's output equals a direct call of the shape package bit for bit at both keys, its reason is None, and
after its warm-up no request count compiles (one GPU)."""

import importlib

import flydsl.compiler as flyc
import pytest
import torch

from amd_kernels.attention import swa_draft_block_common as E
from amd_kernels.attention.swa_draft_block_common import host

W, PAGE, SCALE = 32768, 32, 128**-0.5
SHAPES = [(8, 1, 128), (16, 2, 128)]


def build(heads, kv_heads, reqs, ql, seq=40000):
    g = torch.Generator(device="cuda").manual_seed(reqs)
    blocks = (seq + PAGE - 1) // PAGE
    q = torch.randn(reqs * ql, heads, 128, generator=g, device="cuda").to(torch.bfloat16)
    cache = torch.randn(reqs * blocks + 1, kv_heads, PAGE, 256, generator=g, device="cuda").to(torch.bfloat16)
    bt = (torch.randperm(reqs * blocks, generator=g, device="cuda") + 1).to(torch.int32).view(reqs, blocks)
    sl = torch.full((reqs,), seq, dtype=torch.int32, device="cuda") - torch.arange(reqs, dtype=torch.int32,
                                                                                   device="cuda")
    return (q, cache, bt.contiguous(), sl, ql, SCALE, W, True)


@pytest.mark.parametrize("heads,kv_heads,d", SHAPES)
@pytest.mark.parametrize("reqs,ql", [(1, 8), (3, 6), (12, 8)])
@torch.inference_mode()
def test_entry_equals_package(heads, kv_heads, d, reqs, ql):
    if not E.available():
        pytest.skip("needs gfx950 with FlyDSL")
    a = build(heads, kv_heads, reqs, ql)
    out, ref = torch.zeros_like(a[0]), torch.zeros_like(a[0])
    assert E.swa_draft_block_bf16kv_blocker(*a, out) is None
    assert E.swa_draft_block_bf16kv(*a, out) is out
    importlib.import_module(host._ROUTES.hosts[(heads, kv_heads, d)]).swa_draft_block_bf16kv(*a, ref)
    torch.cuda.synchronize()
    assert torch.equal(out, ref) and bool((out != 0).any())


@pytest.mark.parametrize("heads,kv_heads,d", SHAPES)
@torch.inference_mode()
def test_no_compile_after_entry_warm_up(monkeypatch, heads, kv_heads, d):
    if not E.available():
        pytest.skip("needs gfx950 with FlyDSL")
    E.swa_draft_block_bf16kv_warm_up(torch.device("cuda"), heads, kv_heads, d, 6, W, PAGE, 64)
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", "?"))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting)
    for reqs in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64):
        a = build(heads, kv_heads, reqs, 6, seq=3000)
        E.swa_draft_block_bf16kv(*a, torch.zeros_like(a[0]))
    assert not compiled, compiled
