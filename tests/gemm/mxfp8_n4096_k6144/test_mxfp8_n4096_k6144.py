# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""mxfp8_n4096_k6144 rows against the MXFP8 reference, determinism, graph replay and warm-up."""

import pytest
import torch

from amd_kernels.gemm.mxfp8_common import gemm as G
from amd_kernels.gemm.mxfp8_common.reference import COS_MIN, REL_L2_MAX, compare, mxfp8_linear_reference, quantize_mxfp8
from amd_kernels.gemm.mxfp8_n4096_k6144 import host

K, N = 6144, 4096
MS = [1, 4, 8, 16, 17, 32, 48, 64, 96, 128, 192, 256, 288, 384, 512, 768, 1024, 1536, 4096, 8192]
GRAPH_MS = [4, 48, 128, 512]


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def _inputs(m, n=N, k=K, seed=17):
    torch.manual_seed(seed + m)
    x = (torch.randn(m, k, device="cuda") * 0.5).bfloat16()
    w = (torch.randn(n, k, device="cuda") * 0.05).bfloat16()
    codes, exps = quantize_mxfp8(w)
    return x, codes, exps, G.preshuffle_mxfp8_weight(codes, exps)


@pytest.mark.parametrize("m", MS)
@torch.inference_mode()
def test_rows_match_reference(m):
    require_gfx950()
    x, codes, exps, (w, ws) = _inputs(m)
    out = G.mxfp8_linear(x, w, ws, torch.bfloat16)
    ref = mxfp8_linear_reference(x, codes, exps)
    met = compare(out, ref)
    assert met["cos"] >= COS_MIN and met["rel_l2"] <= REL_L2_MAX, (m, met)
    assert host.select(m, torch.bfloat16, True) is not None
    assert G.prequant_code_tile_rows(m, N, K) > 0 or host.select(m, torch.bfloat16, True).kernel not in ("decode", "decode_fq", "decode_splitk")


@pytest.mark.parametrize("m", GRAPH_MS)
@torch.inference_mode()
def test_graph_replay_and_repeats(m):
    require_gfx950()
    x, _, _, (w, ws) = _inputs(m, seed=91)
    ref = G.mxfp8_linear(x, w, ws, torch.bfloat16)
    for _ in range(3):
        assert torch.equal(G.mxfp8_linear(x, w, ws, torch.bfloat16), ref)
    xs = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = G.mxfp8_linear(xs, w, ws, torch.bfloat16)
    got.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got, ref)


@pytest.mark.parametrize("m", [1, 5, 17, 33, 65, 129, 257])
@torch.inference_mode()
def test_padding_rows(m):
    require_gfx950()
    x, codes, exps, (w, ws) = _inputs(m, seed=7)
    out = G.mxfp8_linear(x, w, ws, torch.bfloat16)
    met = compare(out, mxfp8_linear_reference(x, codes, exps))
    assert met["cos"] >= COS_MIN and met["rel_l2"] <= REL_L2_MAX, (m, met)


@torch.inference_mode()
def test_warmup_no_compile(monkeypatch):
    require_gfx950()
    from flydsl.compiler.jit_function import MlirCompiler

    _, _, _, (w, ws) = _inputs(64)
    G.warmup_mxfp8_gemm_weight(w, ws, 512, torch.bfloat16)
    compiled = []
    real = MlirCompiler.compile

    def counting(*a, **kw):
        compiled.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(MlirCompiler, "compile", counting)
    x = torch.zeros(512, K, device="cuda", dtype=torch.bfloat16)
    for m in MS:
        if m <= 512:
            G.mxfp8_linear(x[:m], w, ws, torch.bfloat16)
    torch.cuda.synchronize()
    assert not compiled, len(compiled)
