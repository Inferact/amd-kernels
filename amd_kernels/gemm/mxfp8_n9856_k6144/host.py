# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 9856 x 6144 MXFP8 GEMM (TP1 sparse QKV projection: 64 q + 4 k + 4 v + 4 iq + 1 ik heads).
N % 256 == 128 runs the persistent 4-wave kernel with native n_tail store masking (no weight padding)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 9856, 6144

ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
16,9856,6144,bf16,decode,16,64,128,1,0,0,0,1,,
32,9856,6144,bf16,decode,32,64,128,3,0,0,0,1,,
64,9856,6144,bf16,decode,64,64,128,3,0,0,0,1,,
96,9856,6144,bf16,decode,96,64,128,3,0,0,0,1,,
128,9856,6144,bf16,decode,128,64,128,4,0,0,0,1,,
2048,9856,6144,bf16,4wave,128,256,128,2,2,1,1,1,,
65536,9856,6144,bf16,4wave,256,256,128,2,2,1,1,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
