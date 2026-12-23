# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 24576 x 6144 MXFP8 GEMM (TP1 dense MLP gate/up projection)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 24576, 6144

ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
16,24576,6144,bf16,decode_fq,16,32,128,2,0,0,0,1,,
32,24576,6144,bf16,decode,32,48,128,1,0,0,0,1,,
64,24576,6144,bf16,decode,64,96,128,2,0,0,0,1,,
96,24576,6144,bf16,decode,96,96,128,3,0,0,0,1,,
128,24576,6144,bf16,decode,128,96,128,2,0,0,0,1,,
192,24576,6144,bf16,decode,96,96,128,1,0,0,0,1,,
256,24576,6144,bf16,decode,128,96,128,1,0,0,0,1,,
384,24576,6144,bf16,decode,128,96,128,1,0,0,0,1,,
2048,24576,6144,bf16,4wave,128,256,128,2,2,1,1,1,,
65536,24576,6144,bf16,4wave,256,256,128,2,2,1,1,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
