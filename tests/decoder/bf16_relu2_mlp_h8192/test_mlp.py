# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The ReLU² MLP against reference.py at the served row counts (decode M = seqs x (k + 1), CUDA graph padding sizes)
and the tier edges, both intermediate sizes: eager, graph replay, bitwise repeats; zero rows stay zero."""
import pytest
import torch
from amd_kernels.decoder.bf16_relu2_mlp_h8192 import (Relu2MlpWorkspace, dequantize_mxfp8, pack_mxfp8_weight,
                                                      pack_weight, quantize_mxfp8, relu2_mlp, unpack_act)
from amd_kernels.decoder.bf16_relu2_mlp_h8192.reference import HIDDEN, relu2_mlp_reference

ROWS = (1, 7, 8, 14, 16, 17, 28, 32, 33, 48, 56, 63, 64, 72, 80, 96, 112, 128, 136, 144, 160, 176, 192, 208, 224, 240,
        252, 256, 270, 272, 288)


def _gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("gfx950 only")


@pytest.fixture(scope="module", params=(1024, 4096))
def weights(request):
    _gpu()
    inter = request.param
    g = torch.Generator().manual_seed(inter)
    w1 = (torch.randn(inter, HIDDEN, generator=g) * 0.02).bfloat16().cuda()
    w2 = (torch.randn(HIDDEN, inter, generator=g) * 0.03).bfloat16().cuda()
    return inter, w1, w2, pack_weight(w1), pack_weight(w2), Relu2MlpWorkspace(inter, torch.device("cuda"))


def check(out, ref, tag):
    cos = torch.nn.functional.cosine_similarity(out.float(), ref.float(), dim=1).min().item()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert cos >= 0.99999 and rel <= 1e-3, (tag, cos, rel)


@pytest.mark.parametrize("rows", ROWS)
def test_mlp(weights, rows):
    inter, w1, w2, w1p, w2p, ws = weights
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    act_ref, out_ref = relu2_mlp_reference(x, w1, w2)
    out = relu2_mlp(ws, x, w1p, w2p)
    torch.cuda.synchronize()
    act = unpack_act(ws.act, rows)
    assert (act.view(torch.int16) != act_ref.view(torch.int16)).float().mean().item() < 2e-3, rows
    check(act, act_ref, ("act", inter, rows))
    check(out, out_ref, ("out", inter, rows))
    first = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = relu2_mlp(ws, x, w1p, w2p)
    for _ in range(3):
        gout.view(torch.int16).fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(gout.view(torch.int16), first.view(torch.int16)), rows


@pytest.mark.parametrize("rows", (7, 72, 145, 288))
def test_zero_rows(weights, rows):
    inter, w1, w2, w1p, w2p, ws = weights
    g = torch.Generator().manual_seed(rows + 1)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    x[0] = 0
    x[rows // 2] = 0
    _, out_ref = relu2_mlp_reference(x, w1, w2)
    out = relu2_mlp(ws, x, w1p, w2p)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out).all())
    assert not out[0].any() and not out[rows // 2].any()
    live = x.any(dim=1)
    check(out[live], out_ref[live], ("out", inter, rows))


@pytest.fixture(scope="module")
def mxfp8_weights():
    _gpu()
    g = torch.Generator().manual_seed(8)
    w1 = (torch.randn(1024, HIDDEN, generator=g) * 0.02).bfloat16().cuda()
    w2 = (torch.randn(HIDDEN, 1024, generator=g) * 0.03).bfloat16().cuda()
    q1, q2 = quantize_mxfp8(w1), quantize_mxfp8(w2)
    return (dequantize_mxfp8(*q1), dequantize_mxfp8(*q2), pack_mxfp8_weight(*q1), pack_mxfp8_weight(*q2),
            Relu2MlpWorkspace(1024, torch.device("cuda"), fp8=True))


@pytest.mark.parametrize("rows", ROWS)
def test_mxfp8(mxfp8_weights, rows):
    d1, d2, p1, p2, ws = mxfp8_weights
    g = torch.Generator().manual_seed(rows + 7)
    x = torch.randn(rows, HIDDEN, generator=g).bfloat16().cuda()
    act_ref, out_ref = relu2_mlp_reference(x, d1, d2)
    out = relu2_mlp(ws, x, p1, p2)
    torch.cuda.synchronize()
    check(unpack_act(ws.act, rows), act_ref, ("act", rows))
    check(out, out_ref, ("out", rows))
    first = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = relu2_mlp(ws, x, p1, p2)
    for _ in range(2):
        gout.view(torch.int16).fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(gout.view(torch.int16), first.view(torch.int16)), rows
