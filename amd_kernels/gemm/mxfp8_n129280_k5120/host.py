# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 129280 x 5120 MXFP8 GEMM (the full-vocabulary lm_head, replicated per rank)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 129280, 5120

# benchmarks/gemm/mxfp8_common/sweep_rows.py --shape 129280,5120 --family prefill --entry codes: the 4-wave row is
# within 1.5 % of the best candidate at every measured M from 128 to 1024
ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
64,129280,5120,bf16,staged_ab,64,128,128,2,2,2,4,1,,
65536,129280,5120,bf16,4wave_nt,256,256,128,2,2,1,1,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
