# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Reduced output: top-8 routed slots (and optionally the shared expert) summed in fp32 to bf16 (H 6144)."""

import functools
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import range_constexpr
from flydsl.expr.typing import Vector as Vec

from .common.launch import _run_compiled

H, TOPK = 6144, 8


@functools.cache
def compile_reduce(*, with_shared: bool):
    name = f"moe_top{TOPK}_{'shared_' if with_shared else ''}sum_h{H}"

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        pr = buffer_ops.create_buffer_resource(P, max_size=False, num_records_bytes=m * TOPK * H * 2)
        sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * H * 2)
        out = buffer_ops.create_buffer_resource(O, max_size=False, num_records_bytes=m * H * 2)
        acc = Vec.filled(8, 0.0, fx.Float32)
        for k in range_constexpr(TOPK):
            v = Vec(buffer_ops.buffer_load(pr, ((row * TOPK + k) * H + col) // 2, vec_width=4, dtype=fx.Int32))
            acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
        if with_shared:
            sh = Vec(buffer_ops.buffer_load(sr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32))
            acc = acc + sh.bitcast(fx.BFloat16).to(fx.Float32)
        buffer_ops.buffer_store((acc).to(fx.BFloat16).bitcast(fx.Int32), out, (row * H + col) // 2)

    @flyc.jit
    def launch(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, m: fx.Int32, stream: fx.Stream):
        kernel(P, S, O, m).launch(grid=(m * 3, 1, 1), block=(256, 1, 1), stream=stream)
    launch.kernel_name = name
    return launch


def reduce_slots(parts: torch.Tensor, shared: torch.Tensor | None = None) -> torch.Tensor:
    m = parts.shape[0]
    out = torch.empty((m, H), device=parts.device, dtype=torch.bfloat16)
    if m:
        s = shared if shared is not None else out  # unread when with_shared is False
        _run_compiled(compile_reduce(with_shared=shared is not None), parts.view(-1), s.view(-1), out.view(-1),
                      m, torch.cuda.current_stream())
    return out
