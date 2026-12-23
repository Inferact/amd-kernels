# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The rows of the 4096 x 2048 MXFP8 GEMM (the indexer wq_b projection; ``gemm.mxfp8_common`` reads them through ``select``)."""

import torch

from amd_kernels.gemm.mxfp8_common.gemm import _Config, parse_rows, select_from_rows

N, K = 4096, 2048

ROWS = parse_rows("""\
M,N,K,out_dtype,kernel,tile_m,tile_n,tile_k,waves_m,waves_n,waves_per_eu,xcd_swizzle,split_k,la_w,la_a,min_m,w_cm
8,4096,2048,bf16,decode_fq,8,32,128,2,0,0,0,1,,
16,4096,2048,bf16,decode_fq,16,32,128,2,0,0,0,1,,
32,4096,2048,bf16,decode_fq,32,64,128,2,0,0,0,1,,
48,4096,2048,bf16,decode,48,64,128,1,0,0,0,1,,
64,4096,2048,bf16,decode,32,64,128,1,0,0,0,1,,
128,4096,2048,bf16,decode,64,64,128,1,0,0,0,1,,
256,4096,2048,bf16,decode,64,64,128,2,0,0,0,1,,
384,4096,2048,bf16,decode,64,128,128,1,0,0,0,1,,
512,4096,2048,bf16,aiter,64,128,256,0,0,2,4,1,,
640,4096,2048,bf16,staged_ab,128,128,128,2,4,2,4,1,,
1024,4096,2048,bf16,aiter,128,128,256,0,0,2,4,1,,
1280,4096,2048,bf16,4wave_nt,256,128,128,2,2,1,1,1,,
2048,4096,2048,bf16,staged_ab,128,256,128,2,4,2,4,1,,
4096,4096,2048,bf16,4wave,256,256,128,2,2,1,1,1,,
8192,4096,2048,bf16,4wave,256,256,128,2,2,1,1,1,,
65536,4096,2048,bf16,4wave,256,256,128,2,2,1,1,1,,
""")

LAUNCHERS = {}  # the common kernels only


def select(m: int, out_dtype: torch.dtype, allow_decode: bool) -> _Config | None:
    return select_from_rows(ROWS, m, N, K, out_dtype, allow_decode)
