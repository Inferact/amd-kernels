# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``vocab_embed_rmsnorm`` on a replicated fp32 [262144, 8192] table against ``reference.py`` (residual bit for bit,
normed within one bf16 ulp) at the served row counts, int32 and int64 ids, invalid ids and zero rows; graph replay
with poisoned outputs; determinism; nothing compiles after the warm-up."""
import pytest
import torch
from amd_kernels.embedding.vocab_embed_rmsnorm_f32_h8192 import (
    VocabTable,
    vocab_embed_rmsnorm,
    vocab_embed_rmsnorm_reference,
    warmup_vocab_embed_rmsnorm,
)

H, V, EPS = 8192, 262144, 1e-12
ROWS = (1, 7, 8, 14, 28, 56, 72, 112, 144, 224, 288, 512, 2048, 16384)
_state = {}


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950 with FlyDSL")


def table():
    if "t" not in _state:
        g = torch.Generator(device="cuda").manual_seed(0)
        t = torch.randn((V, H), generator=g, device="cuda") * 0.02
        t *= torch.exp2(torch.randint(-8, 9, (V, 1), generator=g, device="cuda").float())
        t[11] = 0
        t[12, :7] = torch.tensor([1e-40, -1e-40, -0.0, 3e38, -3e38, 1e-38, 2.0], device="cuda")
        w = 1 + 0.2 * torch.randn(H, generator=g, device="cuda")
        _state["t"] = (t, VocabTable(t), w)
    return _state["t"]


def ids_for(m, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ids = torch.randint(0, V, (m,), generator=g, device="cuda", dtype=dtype)
    special = [11, 12, -1, V, V - 1, 0, 2**31 - 1 if dtype == torch.int32 else 2**40]
    ids[: min(m, len(special))] = torch.tensor(special[: min(m, len(special))], device="cuda", dtype=dtype)
    return ids


def check(res, out, rres, rout):
    assert torch.equal(res.view(torch.int32), rres.view(torch.int32))
    d = (out.float() - rout.float()).abs()
    ulp = torch.where(rout.float() == 0, torch.full_like(d, 1e-45), rout.float().abs() * 2**-7)
    assert ((d <= ulp) | (out == rout)).all()


@pytest.mark.parametrize("dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("m", ROWS)
def test_contract(m, dtype):
    require_gfx950()
    t, vt, w = table()
    ids = ids_for(m, dtype, m)
    res, out = vocab_embed_rmsnorm(ids, vt, w, EPS)
    rres, rout = vocab_embed_rmsnorm_reference(t, ids, w, EPS)
    torch.cuda.synchronize()
    check(res, out, rres, rout)
    res2, out2 = vocab_embed_rmsnorm(ids, vt, w, EPS)
    assert torch.equal(res, res2) and torch.equal(out.view(torch.int16), out2.view(torch.int16))


def test_graph_replay():
    require_gfx950()
    t, vt, w = table()
    m = 144
    ids = ids_for(m, torch.int64, 5)
    res = torch.empty((m, H), device="cuda")
    out = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
    vocab_embed_rmsnorm(ids, vt, w, EPS, residual=res, out=out)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        vocab_embed_rmsnorm(ids, vt, w, EPS, residual=res, out=out)
    for i in range(3):
        ids.copy_(ids_for(m, torch.int64, 100 + i))
        res.fill_(float("nan"))
        out.fill_(float("nan"))
        g.replay()
        rres, rout = vocab_embed_rmsnorm_reference(t, ids, w, EPS)
        torch.cuda.synchronize()
        check(res, out, rres, rout)


def test_warmup_no_compile_after():
    require_gfx950()
    from flydsl.compiler.jit_function import MlirCompiler

    t, vt, w = table()
    warmup_vocab_embed_rmsnorm(vt, w, EPS)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for m in ROWS:
            for dtype in (torch.int32, torch.int64):
                vocab_embed_rmsnorm(ids_for(m, dtype, 1), vt, w, EPS)
        torch.cuda.synchronize()
    finally:
        MlirCompiler.compile = orig
