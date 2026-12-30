# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The lm_head rows (N 129280 x K 5120): the dispatcher's row per window, each row against ``reference.py`` at its
window edges through the codes entry (``mxfp8_gemm``) and the bf16 entry (``mxfp8_linear``), repeats bitwise, graph
replay with a poisoned output and changed inputs, no compile after ``warmup_mxfp8_gemm_weight``."""

import pytest
import torch

from amd_kernels.gemm.mxfp8_common import gemm as G
from amd_kernels.gemm.mxfp8_common.reference import COS_MIN, REL_L2_MAX, compare, mxfp8_gemm_reference, quantize_mxfp8

from ..mxfp8_common.test_gemm import require_gfx950

N, K = 129280, 5120
BF16 = torch.bfloat16
MS = (1, 5, 63, 64, 65, 255, 256, 300, 432, 512, 513, 1024)
_WEIGHTS = {}


def _weights():
    if not _WEIGHTS:
        gen = torch.Generator(device="cuda").manual_seed(N + K)
        w = torch.randn((N, K), device="cuda", generator=gen) * 0.02
        w[::7] *= 16.0  # rows over 4 more binades of scale
        q, s = quantize_mxfp8(w.bfloat16())
        _WEIGHTS["w"] = (q, s, *G.preshuffle_mxfp8_weight(q, s))
    return _WEIGHTS["w"]


def test_dispatch():
    assert (N, K) in G.tuned_shapes(BF16)
    assert G._select_config(64, N, K, BF16, False).kernel == "staged_ab"
    for m in (65, 432, 1024, 65536):
        assert G._select_config(m, N, K, BF16, False).kernel == "4wave_nt"
    assert (N, K) not in G.tuned_shapes(torch.float16)  # bf16 rows only: the blocker declines fp16 out
    rows = G._shape_host(N, K)
    assert all(rows.select(m, torch.float16, d) is None for m in (1, 64, 65, 65536) for d in (True, False))


@pytest.mark.parametrize("m", MS)
@torch.inference_mode()
def test_rows(m):
    require_gfx950()
    qw, sw, w, ws = _weights()
    torch.manual_seed(m)
    x = torch.randn((m, K), device="cuda", dtype=BF16)
    x[:, ::97] *= 64.0
    a, s = quantize_mxfp8(x)
    out = G.mxfp8_gemm(a, s, w, ws, BF16)
    metrics = compare(out, mxfp8_gemm_reference(a, s, qw, sw))
    assert metrics["cos"] >= COS_MIN and metrics["rel_l2"] <= REL_L2_MAX, (m, metrics)
    assert torch.equal(G.mxfp8_gemm(a, s, w, ws, BF16), out)
    assert torch.equal(G.mxfp8_linear(x, w, ws, BF16), out)


@torch.inference_mode()
def test_graph_replay():
    require_gfx950()
    _, _, w, ws = _weights()
    m = 432
    a, s = quantize_mxfp8(torch.randn((m, K), device="cuda", dtype=BF16))
    G.mxfp8_gemm(a, s, w, ws, BF16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = G.mxfp8_gemm(a, s, w, ws, BF16)
    for seed in (1, 2):
        torch.manual_seed(seed)
        a2, s2 = quantize_mxfp8(torch.randn((m, K), device="cuda", dtype=BF16))
        a.copy_(a2)
        s.copy_(s2)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, G.mxfp8_gemm(a2, s2, w, ws, BF16)), seed


@torch.inference_mode()
def test_no_compile_after_warmup(monkeypatch):
    """After ``warmup_mxfp8_gemm_weight`` up to 1024 rows nothing compiles at any M of 1-1024, through the codes and
    the bf16 entries."""
    from flydsl.compiler.jit_function import MlirCompiler

    require_gfx950()
    _, _, w, ws = _weights()
    G.warmup_mxfp8_gemm_weight(w, ws, 1024, BF16)
    torch.cuda.synchronize()
    compiled = []
    real = MlirCompiler.compile

    def counting(self, *a, **kw):
        compiled.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(MlirCompiler, "compile", counting)
    x = torch.zeros((1024, K), device="cuda", dtype=BF16)
    for m in range(1, 1025):
        G.mxfp8_linear(x[:m], w, ws, BF16)
        q, s = G.mxfp8_e4m3_quantize_aiter(x[:m])
        G.mxfp8_gemm(q, s, w, ws, BF16)
    torch.cuda.synchronize()
    assert not compiled, len(compiled)
