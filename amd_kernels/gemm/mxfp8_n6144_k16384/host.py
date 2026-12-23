# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 6144 x 16384 MXFP8 GEMM (the o_proj projection; ``gemm.mxfp8_common`` reads them through ``select``)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 6144, 16384

ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
16,6144,16384,bf16,decode,16,32,128,2,0,0,0,1,,
32,6144,16384,bf16,decode,32,32,128,2,0,0,0,1,,
64,6144,16384,bf16,decode,64,32,128,4,0,0,0,1,,
96,6144,16384,bf16,decode,64,48,128,2,0,0,0,1,,
128,6144,16384,bf16,decode,64,48,128,2,0,0,0,1,,
192,6144,16384,bf16,decode,96,48,128,2,0,0,0,1,,
256,6144,16384,bf16,decode,128,48,128,4,0,0,0,1,,
384,6144,16384,bf16,decode,96,96,128,4,0,0,0,1,,
512,6144,16384,bf16,staged_ab,128,256,128,2,4,2,4,2,,
2048,6144,16384,bf16,4wave_nt,256,256,128,2,2,1,1,1,,
65536,6144,16384,bf16,4wave_nt,256,256,128,2,2,1,1,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
