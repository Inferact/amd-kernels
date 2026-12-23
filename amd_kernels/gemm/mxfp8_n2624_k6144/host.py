# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 2624 x 6144 MXFP8 GEMM (the fused qkv_a projection; ``gemm.mxfp8_common`` reads them through ``select``)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 2624, 6144

ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
4,2624,6144,bf16,decode_fq,4,32,128,2,0,0,0,1,8,2
8,2624,6144,bf16,decode_fq,8,32,128,2,0,0,0,1,8,4
16,2624,6144,bf16,decode_fq,16,32,128,2,0,0,0,1,,
32,2624,6144,bf16,decode,32,32,128,1,0,0,0,1,,
64,2624,6144,bf16,decode,32,32,128,2,0,0,0,1,,
128,2624,6144,bf16,decode,64,32,128,3,0,0,0,1,,
256,2624,6144,bf16,decode,128,32,128,3,0,0,0,1,,
384,2624,6144,bf16,decode,96,64,128,3,0,0,0,1,,
1024,2624,6144,bf16,aiter,128,64,256,0,0,2,4,1,,
8192,2624,6144,bf16,staged_ab,128,64,128,2,2,2,4,1,,
2048,2624,6144,bf16,staged_ab,128,64,128,2,2,2,4,1,,
65536,2624,6144,bf16,staged_ab,128,64,128,2,2,2,4,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
