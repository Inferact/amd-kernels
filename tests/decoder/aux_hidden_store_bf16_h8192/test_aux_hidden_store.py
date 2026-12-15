# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``aux_hidden_store`` against ``reference.py`` (bit for bit) at the served row counts (decode graph sizes, DBO
prefill micro-batches) into each 8192-column slice of the five-layer draft staging buffer: specials (inf, nan, ties,
subnormals), the other columns untouched, graph replay with poisoned outputs, nothing compiles after the warm-up."""
import pytest
import torch
from amd_kernels.decoder.aux_hidden_store_bf16_h8192 import (
    aux_hidden_store,
    aux_hidden_store_reference,
    warmup_aux_hidden_store,
)

H = 8192
LAYERS = 5
ROWS = (1, 7, 8, 14, 28, 56, 72, 112, 144, 224, 288, 512, 1023, 1024, 2048, 8192, 16384)


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950 with FlyDSL")


def make(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, H), generator=g, device="cuda") * 4
    x *= torch.exp2(torch.randint(-20, 20, (m, 1), generator=g, device="cuda").float())
    x[:, :8] = torch.tensor([float("inf"), -float("inf"), float("nan"), 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, 1e-40,
                             -0.0, 3.4e38], device="cuda")
    return x


@pytest.mark.parametrize("m", ROWS)
def test_contract(m):
    require_gfx950()
    x = make(m, m)
    for layer in (0, 3, LAYERS - 1):
        staging = torch.full((m, LAYERS * H), 7.0, dtype=torch.bfloat16, device="cuda")
        ref = staging.clone()
        aux_hidden_store(x, staging[:, layer * H:(layer + 1) * H])
        aux_hidden_store_reference(x, ref[:, layer * H:(layer + 1) * H])
        torch.cuda.synchronize()
        assert torch.equal(staging.view(torch.int16), ref.view(torch.int16))


def test_graph_replay():
    require_gfx950()
    m = 288
    x = make(m, 1)
    staging = torch.zeros((m, LAYERS * H), dtype=torch.bfloat16, device="cuda")
    aux_hidden_store(x, staging[:, H:2 * H])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        aux_hidden_store(x, staging[:, H:2 * H])
    for i in range(3):
        x.mul_(0.5).add_(0.25)
        staging.fill_(float("nan"))
        g.replay()
        ref = torch.empty((m, H), dtype=torch.bfloat16, device="cuda")
        aux_hidden_store_reference(x, ref)
        torch.cuda.synchronize()
        assert torch.equal(staging[:, H:2 * H].view(torch.int16), ref.view(torch.int16))
        assert torch.isnan(staging[:, :H].float()).all()


def test_warmup_no_compile_after():
    require_gfx950()
    from flydsl.compiler.jit_function import MlirCompiler

    warmup_aux_hidden_store()
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for m in ROWS:
            staging = torch.empty((m, LAYERS * H), dtype=torch.bfloat16, device="cuda")
            aux_hidden_store(make(m, 2), staging[:, 2 * H:3 * H])
        torch.cuda.synchronize()
    finally:
        MlirCompiler.compile = orig
