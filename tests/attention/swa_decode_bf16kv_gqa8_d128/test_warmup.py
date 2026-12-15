# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Nothing compiles after the entry's warm-up (root README, rule 4): the first call of a mode (rows per request,
window, causal, KV heads, page, heads) compiles every launch plan; then 1..32 requests compile nothing."""

import torch
from amd_kernels import warm_up
from amd_kernels.attention.swa_decode_bf16kv_gqa8_d128 import swa_decode_bf16kv

from .test_decode import SM_SCALE, W, make_batch, require_gfx950


@torch.inference_mode()
def test_warmup_no_compile_after():
    require_gfx950()
    from flydsl.compiler.jit_function import MlirCompiler

    warm_up.set_auto(True)
    try:
        for ql in (7, 9):
            gen = torch.Generator().manual_seed(ql)
            pool, bt, seq_lens, qsl, q = make_batch(32, ql, gen)
            swa_decode_bf16kv(q[:ql], pool, bt[:1], seq_lens[:1], qsl[:2], ql, SM_SCALE, W, True)
            orig = MlirCompiler.compile

            def unexpected(*a, **kw):
                raise AssertionError("compile after warm-up")

            MlirCompiler.compile = unexpected
            try:
                for reqs in range(1, 33):
                    rows = int(qsl[reqs])
                    swa_decode_bf16kv(q[:rows], pool, bt[:reqs], seq_lens[:reqs], qsl[:reqs + 1], ql, SM_SCALE, W,
                                      True)
                torch.cuda.synchronize()
            finally:
                MlirCompiler.compile = orig
    finally:
        warm_up.set_auto(False)
