# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``swiglu_mxfp8`` (I = 12288) against standard SwiGLU + the MXFP8 quantizer, bit for bit; graph replay."""
import pytest
import torch

from amd_kernels.activation.swiglu_mxfp8_i12288 import swiglu_mxfp8, warmup_swiglu_mxfp8
from amd_kernels.activation.swiglu_mxfp8_i12288.reference import quantize_mxfp8, swiglu_standard

I = 12288
ROWS = [1, 7, 8, 13, 16, 17, 63, 65, 127, 129, 224, 256, 448, 512, 704, 705, 896, 1024, 1792, 2048]
TILES = [16, 32, 64, 128]


def _gate_up(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, 2 * I), generator=g, device="cuda") * 3.0
    x *= torch.exp2(torch.randint(-5, 6, (m, 1), generator=g, device="cuda").float())
    x[:, :8] = torch.tensor([7.0, 7.5, -7.0, -9.0, 0.0, -0.0, 1e-30, 30.0], device="cuda")
    return x.bfloat16()


def _today(x, tile):
    from amd_kernels.gemm.mxfp8_common import gemm as G

    act = swiglu_standard(x)
    if tile:
        return G.mxfp8_e4m3_quantize_shuffled(act, tile)
    return G.mxfp8_e4m3_quantize_aiter(act)


def _codes_eq(got, ref, m, tile):
    gq, rq = got.view(torch.uint8), ref.view(torch.uint8)
    if not tile:
        assert torch.equal(gq[:m], rq[:m])
        return
    full = m // 16 * 16
    assert torch.equal(gq[:full], rq[:full])
    if m % 16:
        blk = gq[full:full + 16].reshape(I // 64, 4, 16, 16)[:, :, : m % 16]
        rblk = rq[full:full + 16].reshape(I // 64, 4, 16, 16)[:, :, : m % 16]
        assert torch.equal(blk, rblk)


def _scales_eq(gs, rs, m):
    from aiter.ops.shuffle import shuffle_scale_a16w4

    rows = gs.shape[0]
    idx = torch.arange(rows, device=gs.device, dtype=torch.int32)[:, None].expand(rows, I // 32).contiguous()
    row_of = shuffle_scale_a16w4(idx, 1, False).reshape(-1)
    real = row_of < m
    assert torch.equal(gs.reshape(-1)[real], rs[:rows].reshape(-1)[real])


@pytest.mark.parametrize("m", ROWS)
def test_rowmajor_bitwise(m):
    if not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    x = _gate_up(m, m)
    got = swiglu_mxfp8(x, 0)
    ref = _today(x, 0)
    assert torch.equal(got[0][:m].view(torch.uint8), ref[0][:m].view(torch.uint8))
    _scales_eq(got[1], ref[1].view(torch.uint8), m)
    q_ref, _ = quantize_mxfp8(swiglu_standard(x))
    assert torch.equal(got[0][:m].view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.parametrize("m", [7, 17, 70, 129, 256])
@pytest.mark.parametrize("tile", TILES)
def test_tiled_bitwise(m, tile):
    if not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    x = _gate_up(m, 7 * m + tile)
    got = swiglu_mxfp8(x, tile)
    ref = _today(x, tile)
    _codes_eq(got[0], ref[0], m, tile)
    _scales_eq(got[1], ref[1].view(torch.uint8), m)


@pytest.mark.parametrize("m", (7, 17, 70, 112, 224))
def test_graph_and_determinism(m):
    if not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    tile = 32
    xs = [_gate_up(m, 500 + i) for i in range(4)]
    eager = [swiglu_mxfp8(x, tile) for x in xs]
    q = torch.empty_like(eager[0][0])
    s = torch.empty_like(eager[0][1])
    graph = torch.cuda.CUDAGraph()
    src = xs[0].clone()
    with torch.cuda.graph(graph):
        swiglu_mxfp8(src, tile, q_out=q, scale_out=s)
    for x, (eq, es) in zip(xs, eager):
        src.copy_(x)
        q.view(torch.uint8).fill_(0x7f)
        s.fill_(0xff)
        graph.replay()
        torch.cuda.synchronize()
        _codes_eq(q, eq, m, tile)
        _scales_eq(s, es, m)
    again = swiglu_mxfp8(xs[1], tile)
    _codes_eq(again[0], eager[1][0], m, tile)


def test_no_compile_after_warmup():
    if not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    from amd_kernels.activation.swiglu_mxfp8_i12288 import host

    host._get_kernel.cache_clear()
    warmup_swiglu_mxfp8()
    before = host._get_kernel.cache_info().currsize
    for m in (1, 7, 70, 705, 1024):
        x = _gate_up(m, 3 * m)
        for tile in (0, 16, 64):
            swiglu_mxfp8(x, tile)
    assert host._get_kernel.cache_info().currsize == before


def test_zero_rows():
    if not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    x = torch.empty((0, 2 * I), device="cuda", dtype=torch.bfloat16)
    q, scales = swiglu_mxfp8(x, 0)
    assert q.numel() == scales.numel() == 0
