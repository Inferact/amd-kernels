# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``prepare_mxfp8_gate_up_swiglu_mxfp8_prefill``: the 4-wave gate_up GEMM with the clamped SwiGLU + MXFP8 epilogue
reading the plain [gate; up] (16, 16)-preshuffled weight in place (paired 16-row loads).

- The paired loads give the bytes of the same kernel on a weight copy permuted by ``swiglu_row_permutation``.
- ``exp_rcp``: bit for bit the unfused chain on the same weight (the (16, 16)-preshuffle blockscale gate_up GEMM,
  ``silu_and_mul(limit)``, group-32 MXFP8 quant); ``full``: bit for bit ``gate_up_swiglu_reference``'s epilogue on
  that GEMM's bf16 output; ``rcp``: hardware exp2 / rcp (paired loads only).
- CUDA graph capture and replay; nothing compiles after ``prepare``.
- The blocker: row floor and ceiling, operand dtypes, shapes, layout and device.
"""

import pytest
import torch

from amd_kernels.gemm import prepare_mxfp8_gate_up_swiglu_mxfp8_prefill
from amd_kernels.gemm.mxfp8_common import gate_up_swiglu as GS
from amd_kernels.gemm.mxfp8_common import gemm as G
from amd_kernels.gemm.mxfp8_common.mxfp8_gemm_4wave import swiglu_row_permutation
from amd_kernels.routes import available

pytestmark = pytest.mark.skipif(not available(), reason="needs gfx950 with FlyDSL")

N, K, LIMIT = 4608, 5120, 10.0
F8 = torch.float8_e4m3fn


def _block_quant(n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, generator=g, device="cuda") * 0.05
    b = w.view(n // 32, 32, k // 32, 32)
    e = (b.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448).log2().ceil().add(127).clamp(0, 254)
    codes = (b * torch.exp2(127 - e)[:, None, :, None]).reshape(n, k).to(F8)
    return codes, e.to(torch.uint8)


def _gate_up_bf16(q, s, blk, wp):
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale

    e8 = torch.float8_e8m0fnu
    return gemm_a8w8_blockscale(q, wp.view(F8), s.view(e8), blk.view(e8), dtype=torch.bfloat16, isBpreshuffled=True)


def _act(m, seed):
    from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

    g = torch.Generator(device="cuda").manual_seed(seed)
    return quantize_mxfp8(torch.randn(m, K, generator=g, device="cuda").bfloat16())


@pytest.fixture(scope="module")
def weight():
    from aiter.ops.shuffle import shuffle_weight

    codes, blk = _block_quant(N, K, 1)
    return codes, blk, shuffle_weight(codes, layout=(16, 16))


@pytest.mark.parametrize("variant", GS.PREFILL_VARIANTS)
@pytest.mark.parametrize("m", [2048, 2081, 4096])
def test_paired_equals_permuted_copy(weight, variant, m):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight

    codes, blk, wp = weight
    perm = torch.tensor(swiglu_row_permutation(N), device="cuda")
    wp_p = shuffle_weight(codes[perm].contiguous(), layout=(16, 16))
    ss_p = shuffle_scale_a16w4(blk.repeat_interleave(32, 0)[perm].contiguous(), 1, False)
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant=variant)
    assert not isinstance(h, str), h
    assert torch.equal(h.row_scale, ss_p)
    q, s = _act(m, m)
    got_c, got_s = h(q, s)
    ref_c, ref_s = G.mxfp8_gate_up_swiglu_4w(q, G._preshuffle_activation_scale(s), wp_p, ss_p, LIMIT, variant=variant)
    assert torch.equal(got_c.view(torch.uint8), ref_c.view(torch.uint8))
    assert torch.equal(got_s, ref_s)


@pytest.mark.parametrize("m", [2048, 2081, 15744])
def test_exp_rcp_bitwise_to_the_unfused_chain(weight, m):
    from aiter import silu_and_mul
    from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant

    _, blk, wp = weight
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant="exp_rcp")
    q, s = _act(m, m)
    gu = _gate_up_bf16(q, s, blk, wp)
    mid = torch.empty((m, N // 2), dtype=torch.bfloat16, device="cuda")
    silu_and_mul(mid, gu, LIMIT)
    ref_c, ref_s = per_1x32_mx_quant(mid, quant_mode="fp8")
    got_c, got_s = h(q, s)
    assert torch.equal(got_c.view(torch.uint8), ref_c[:m].view(torch.uint8))
    assert torch.equal(got_s, ref_s.view(torch.uint8)[:m])


@pytest.mark.parametrize("m", [2048, 2081, 15744])
def test_full_is_the_reference_epilogue(weight, m):
    from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

    _, blk, wp = weight
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant="full")
    q, s = _act(m, m)
    gu = _gate_up_bf16(q, s, blk, wp).float()
    gate = torch.clamp(gu[:, : N // 2], max=LIMIT)
    up = torch.clamp(gu[:, N // 2 :], min=-LIMIT, max=LIMIT) + 0.0
    ref_c, ref_s = quantize_mxfp8((torch.nn.functional.silu(gate).bfloat16().float() * up).bfloat16())
    got_c, got_s = h(q, s)
    assert torch.equal(got_c.view(torch.uint8), ref_c.view(torch.uint8))
    assert torch.equal(got_s, ref_s)


@pytest.mark.parametrize("m", [2048, 4127])
def test_graph_replay(weight, m):
    _, blk, wp = weight
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant="exp_rcp")
    q, s = _act(m, 7)
    h(q, s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        codes, scales = h(q, s)
    for seed in (8, 9):
        q2, s2 = _act(m, seed)
        q.copy_(q2)
        s.copy_(s2)
        ref_c, ref_s = h(q2, s2)
        codes.view(torch.uint8).fill_(255)
        scales.fill_(255)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(codes.view(torch.uint8), ref_c.view(torch.uint8)) and torch.equal(scales, ref_s)


@pytest.mark.parametrize("variant", GS.PREFILL_VARIANTS)
def test_prepare_compiles_every_kernel(weight, variant):
    from flydsl.compiler.jit_function import MlirCompiler

    _, blk, wp = weight
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, limit=LIMIT, variant=variant)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after prepare")

    MlirCompiler.compile = unexpected
    try:
        for m in (2048, 2081, 4096, 8192, 15744):
            h(*_act(m, 5))
        torch.cuda.synchronize()
    finally:
        MlirCompiler.compile = orig


def test_blocker(weight):
    _, blk, wp = weight
    h = prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk)
    q, s = _act(GS.PREFILL_MIN_ROWS, 3)
    assert h.blocker(q, s) is None
    assert h.blocker(q[:-1], s[:-1]) is not None  # below the row floor
    assert h.blocker(q.view(torch.uint8), s) is not None
    assert h.blocker(q, s[:, :-1].contiguous()) is not None
    assert h.blocker(q, s.t().contiguous().t()) is not None  # column-major scales
    assert h.blocker(q.cpu(), s.cpu()) is not None
    m = GS.PREFILL_MAX_ROWS
    big_q = torch.empty(m + 1, K, dtype=F8, device="cuda")
    big_s = torch.empty(m + 1, K // 32, dtype=torch.uint8, device="cuda")
    assert h.blocker(big_q[:m], big_s[:m]) is None
    assert h.blocker(big_q, big_s) is not None
    assert isinstance(prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp, blk, variant="fast"), str)
    assert isinstance(prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(wp[:, :4096].contiguous(), blk), str)
