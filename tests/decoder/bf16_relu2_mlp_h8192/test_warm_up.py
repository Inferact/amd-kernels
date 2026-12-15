# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Rule 4: the first call of each intermediate size warms every row tier up (no launch inside a warm-up); then the
served row counts, eager and in a graph, compile nothing."""
import pytest
import torch
from amd_kernels import warm_up
from amd_kernels.decoder.bf16_relu2_mlp_h8192 import Relu2MlpWorkspace, pack_weight, relu2_mlp
from amd_kernels.decoder.bf16_relu2_mlp_h8192.reference import HIDDEN
from flydsl.compiler.jit_function import CompiledFunction, MlirCompiler

SERVED = (1, 7, 14, 16, 17, 28, 56, 64, 72, 112, 144, 160, 224, 256, 288)


@pytest.mark.parametrize("inter", (1024, 4096))
def test_warm_up_then_no_compile(inter):
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    warm_up.set_auto(True)
    launches = []
    launch = CompiledFunction.__call__

    def spy(self, *args):
        if warm_up._in_warm_up.get():
            launches.append(1)
        return launch(self, *args)

    CompiledFunction.__call__ = spy
    real = MlirCompiler.compile
    compiles = []

    def counting(*a, **kw):
        compiles.append(1)
        return real(*a, **kw)

    try:
        dev = torch.device("cuda")
        w1p = pack_weight(torch.zeros(inter, HIDDEN, dtype=torch.bfloat16, device=dev))
        w2p = pack_weight(torch.zeros(HIDDEN, inter, dtype=torch.bfloat16, device=dev))
        ws = Relu2MlpWorkspace(inter, dev)
        relu2_mlp(ws, torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device=dev), w1p, w2p)
        torch.cuda.synchronize()
        assert not launches, f"{len(launches)} launches inside a warm-up"
        late0 = warm_up.late_compiles()
        MlirCompiler.compile = counting
        for rows in SERVED:
            x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16, device=dev)
            relu2_mlp(ws, x, w1p, w2p)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = relu2_mlp(ws, x, w1p, w2p)
            graph.replay()
            torch.cuda.synchronize()
            assert not compiles, f"{len(compiles)} compiles at {rows} rows"
            assert bool(torch.isfinite(out).all())
        assert warm_up.late_compiles() == late0
    finally:
        MlirCompiler.compile = real
        CompiledFunction.__call__ = launch
        warm_up.set_auto(False)
