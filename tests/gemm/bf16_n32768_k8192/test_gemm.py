# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""amd_kernels.gemm.bf16_n32768_k8192 against its fp64 reference: the served verify / draft rows and the graph padding
rows, both weight layouts and output dtypes, row bits independent of M and of the tile variant, CUDA graph replay,
warm-up."""
import pytest
import torch

from amd_kernels.gemm.bf16_n32768_k8192 import (OUT_DTYPES, bf16_gemm_n32768_k8192, shuffle_weight, unshuffle_weight,
                                                warmup_bf16_gemm_n32768_k8192)
from amd_kernels.gemm.bf16_n32768_k8192.reference import K, N, bf16_gemm_n32768_k8192_reference

MS = [1, 6, 7, 8, 14, 16, 17, 28, 32, 48, 56, 64, 72, 96, 112, 128, 144, 160, 192, 224, 256, 288, 300, 512, 600]


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    return {False: w, True: shuffle_weight(w)}


L2 = {torch.bfloat16: 1e-3, torch.float32: 1e-5}  # reference.py, per output dtype


def check_numeric(y, ref):
    yf, rf = y.double(), ref.double()
    cos = torch.nn.functional.cosine_similarity(yf, rf, dim=1)
    l2 = (yf - rf).norm(dim=1) / rf.norm(dim=1)
    assert bool(torch.all(cos >= 0.99999)), cos.min().item()
    assert bool(torch.all(l2 <= L2[y.dtype])), l2.max().item()


def bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def test_shuffle_is_a_permutation(weights):
    w, ws = weights[False], weights[True]
    assert torch.equal(unshuffle_weight(ws).view(torch.int16), w.view(torch.int16))


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("m", MS)
def test_reference(weights, shuffled, m, out_dtype):
    w = weights[shuffled]
    x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
    y = torch.full((m, N), float("nan"), device="cuda", dtype=out_dtype)
    bf16_gemm_n32768_k8192(x, w, y, shuffled=shuffled)
    check_numeric(y, bf16_gemm_n32768_k8192_reference(x, weights[False], out_dtype))
    old = y.clone()
    y.fill_(float("nan"))
    bf16_gemm_n32768_k8192(x, w, y, shuffled=shuffled)
    assert torch.equal(bits(y), bits(old))
    if out_dtype == torch.float32:  # the bf16 output is these sums rounded once
        assert torch.equal(bits(y.bfloat16()), bits(bf16_gemm_n32768_k8192(x, w, shuffled=shuffled)))


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
def test_rows_independent_of_m_and_layout(weights, out_dtype):
    x = torch.randn(300, K, device="cuda").to(torch.bfloat16)
    full = bf16_gemm_n32768_k8192(x, weights[True], shuffled=True, out_dtype=out_dtype)
    for m in (7, 72, 144, 288):
        part = bf16_gemm_n32768_k8192(x[:m].contiguous(), weights[False], shuffled=False, out_dtype=out_dtype)
        assert torch.equal(bits(part), bits(full[:m])), m


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
def test_column_slice_output(weights, out_dtype):
    x = torch.randn(14, K, device="cuda").to(torch.bfloat16)
    wide = torch.zeros(14, 2 * N, dtype=out_dtype, device="cuda")
    bf16_gemm_n32768_k8192(x, weights[True], wide[:, N:], shuffled=True)
    ref = bf16_gemm_n32768_k8192(x, weights[True], shuffled=True, out_dtype=out_dtype)
    assert torch.equal(bits(wide[:, N:]), bits(ref))
    assert bool((wide[:, :N] == 0).all())


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
@pytest.mark.parametrize("m", [7, 72, 288])
def test_graph_replay(weights, m, out_dtype):
    w = weights[True]
    x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
    y = torch.empty(m, N, dtype=out_dtype, device="cuda")
    bf16_gemm_n32768_k8192(x, w, y, shuffled=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        bf16_gemm_n32768_k8192(x, w, y, shuffled=True)
    for _ in range(3):
        x.copy_(torch.randn(m, K, device="cuda").to(torch.bfloat16))
        y.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        check_numeric(y, bf16_gemm_n32768_k8192_reference(x, weights[False], out_dtype))


@pytest.mark.parametrize("out_dtype", OUT_DTYPES)
def test_warmup_no_compile_after(weights, out_dtype):
    from flydsl.compiler.jit_function import MlirCompiler

    warmup_bf16_gemm_n32768_k8192(torch.device("cuda"), True, out_dtype)
    x = torch.randn(600, K, device="cuda").to(torch.bfloat16)
    orig = MlirCompiler.compile

    def unexpected(*a, **kw):
        raise AssertionError("compile after warm-up")

    MlirCompiler.compile = unexpected
    try:
        for m in range(1, 601, 7):  # above MAX_M: launches of MAX_M rows
            bf16_gemm_n32768_k8192(x[:m], weights[True], shuffled=True, out_dtype=out_dtype)
        torch.cuda.synchronize()
    finally:
        MlirCompiler.compile = orig
