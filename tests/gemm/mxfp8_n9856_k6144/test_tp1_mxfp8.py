# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Correctness tests for TP1 MXFP8 GEMM shapes, including native N % 256 == 128 n_tail (9856 x 6144)."""

import pytest
import torch

from amd_kernels.gemm import mxfp8_linear, mxfp8_linear_blocker, mxfp8_linear_shapes
from amd_kernels.gemm.mxfp8_common import gemm
from amd_kernels.gemm.mxfp8_common.reference import dequantize_mxfp8 as dequant_mxfp8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")


@pytest.mark.parametrize("shape", [(9856, 6144), (9216, 6144), (24576, 6144), (6144, 12288)])
def test_tp1_shapes_registered(shape):
    assert shape in mxfp8_linear_shapes()
    assert shape in gemm.tuned_shapes(torch.bfloat16)


@pytest.mark.parametrize("m", [16, 128, 129, 512, 2048, 3584, 3585, 4096])
def test_n9856_k6144_native_ntail_accuracy(m):
    n, k = 9856, 6144
    torch.manual_seed(m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.25
    w_raw = (torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    ws_raw = torch.randint(122, 129, (n, k // 32), dtype=torch.uint8, device="cuda")
    ref = x.float() @ dequant_mxfp8(w_raw, ws_raw).t()

    w = w_raw.clone()
    ws = ws_raw.clone()
    assert gemm.preshuffle_mxfp8_weight_(w, ws)
    assert mxfp8_linear_blocker(x, w, ws, torch.bfloat16) is None

    out = mxfp8_linear(x, w, ws, torch.bfloat16)
    assert out.shape == (m, n) and out.dtype == torch.bfloat16
    # Check both full matrix and the final 128-column n_tail slice [9728:9856]
    cos_full = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    cos_tail = torch.nn.functional.cosine_similarity(
        out[:, 9728:].float().flatten(), ref[:, 9728:].flatten(), dim=0
    ).item()
    assert cos_full > 0.999, f"M={m} full cosine={cos_full}"
    assert cos_tail > 0.999, f"M={m} tail [9728:9856] cosine={cos_tail}"


@pytest.mark.parametrize("m,expected_tail", [(3584, (2, 2)), (4096, (2, 4))])
def test_n9856_k6144_ntail_no_oob_write(m, expected_tail):
    """Verify native n_tail store masking drops OOB columns without touching memory past out."""
    n, k = 9856, 6144
    cfg = gemm._select_config(m, n, k, torch.bfloat16, allow_decode=True)
    plan = gemm._fourwave_plan(m, n, cfg)
    assert any(tiles == expected_tail for tiles, _, _ in plan), f"M={m} plan={plan}"

    torch.manual_seed(m + 17)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.25
    w = (torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    ws = torch.randint(122, 129, (n, k // 32), dtype=torch.uint8, device="cuda")
    assert gemm.preshuffle_mxfp8_weight_(w, ws)

    xq, xs = gemm.mxfp8_e4m3_quantize_aiter(x)
    sentinel = torch.tensor(123.0, dtype=torch.bfloat16, device="cuda")
    backing = torch.full((m + 4, n), sentinel, dtype=torch.bfloat16, device="cuda")
    out = backing[:m]
    gemm._launch_fourwave(cfg, xq, xs, w, ws, out)
    assert torch.all(backing[m:] == sentinel), f"M={m} n_tail overwrote guard rows past out!"


@pytest.mark.parametrize("shape", [(9216, 6144), (24576, 6144), (6144, 12288)])
@pytest.mark.parametrize("m", [16, 1024, 4096])
def test_tp1_dense_shapes_accuracy(shape, m):
    n, k = shape
    torch.manual_seed(n + m)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.25
    w_raw = (torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    ws_raw = torch.randint(122, 129, (n, k // 32), dtype=torch.uint8, device="cuda")
    ref = x.float() @ dequant_mxfp8(w_raw, ws_raw).t()

    w, ws = w_raw.clone(), ws_raw.clone()
    assert gemm.preshuffle_mxfp8_weight_(w, ws)
    out = mxfp8_linear(x, w, ws, torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.999, f"shape={shape} M={m} cosine={cos}"
