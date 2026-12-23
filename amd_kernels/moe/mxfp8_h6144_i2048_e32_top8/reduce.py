# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Reduced output: top-8 routed slots (and optionally the shared expert) summed in fp32 to bf16 (H 6144)."""

import functools
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from .common.launch import _run_compiled

H, TOPK, E = 6144, 8, 32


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


@functools.cache
def compile_reduce_masked(*, with_shared: bool, map_ids: bool = False):
    name = (f"moe_masked_top{TOPK}_{'shared_' if with_shared else ''}"
            f"{'map_' if map_ids else ''}sum_h{H}")

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, IDS: fx.Tensor, EMAP: fx.Tensor,
               m: fx.Int32, global_E: fx.Int32):
        tx = fx.thread_idx.x
        row, chunk = fx.block_idx.x // 3, fx.block_idx.x % 3
        col = chunk * 2048 + tx * 8
        pr = buffer_ops.create_buffer_resource(P, max_size=False, num_records_bytes=m * TOPK * H * 2)
        sr = buffer_ops.create_buffer_resource(S, max_size=False, num_records_bytes=m * H * 2)
        out = buffer_ops.create_buffer_resource(O, max_size=False, num_records_bytes=m * H * 2)
        ir = buffer_ops.create_buffer_resource(IDS, max_size=False, num_records_bytes=m * TOPK * 4)
        er = buffer_ops.create_buffer_resource(EMAP, max_size=False,
                                               num_records_bytes=global_E * 4)
        acc = Vec.filled(8, 0.0, fx.Float32)
        for k in range_constexpr(TOPK):
            raw = fx.Int32(buffer_ops.buffer_load(ir, row * TOPK + k, vec_width=1,
                                                  dtype=fx.Int32, is_scalar=True))
            if const_expr(map_ids):
                ok_g = (raw >= 0) & (raw < global_E)
                e = fx.Int32(buffer_ops.buffer_load(er, ok_g.select(raw, 0), vec_width=1,
                                                    dtype=fx.Int32, is_scalar=True))
                valid = ok_g & (e >= 0) & (e < E)
            else:
                e = raw
                valid = (e >= 0) & (e < E)
            if valid:
                v = Vec(buffer_ops.buffer_load(pr, ((row * TOPK + k) * H + col) // 2,
                                               vec_width=4, dtype=fx.Int32))
                acc = acc + v.bitcast(fx.BFloat16).to(fx.Float32)
        if with_shared:
            sh = Vec(buffer_ops.buffer_load(sr, (row * H + col) // 2, vec_width=4, dtype=fx.Int32))
            acc = acc + sh.bitcast(fx.BFloat16).to(fx.Float32)
        buffer_ops.buffer_store((acc).to(fx.BFloat16).bitcast(fx.Int32), out, (row * H + col) // 2)

    @flyc.jit
    def launch(P: fx.Tensor, S: fx.Tensor, O: fx.Tensor, IDS: fx.Tensor, EMAP: fx.Tensor,
               m: fx.Int32, global_E: fx.Int32, stream: fx.Stream):
        kernel(P, S, O, IDS, EMAP, m, global_E).launch(grid=(m * 3, 1, 1), block=(256, 1, 1),
                                                       stream=stream)
    launch.kernel_name = name
    return launch


def reduce_slots_masked(parts: torch.Tensor, topk_ids: torch.Tensor,
                        shared: torch.Tensor | None = None, *, out: torch.Tensor | None = None,
                        expert_map: torch.Tensor | None = None) -> torch.Tensor:
    """Sum the valid top-k slots in fixed slot order, optionally with shared.

    ``expert_map`` maps global ids (topk_ids) to local ids; when given only slots mapped to
    [0, E) are summed. ``out`` writes the BF16 [M, H] result in place."""
    m = parts.shape[0]
    if out is None:
        out = torch.empty((m, H), device=parts.device, dtype=torch.bfloat16)
    elif tuple(out.shape) != (m, H) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("out must be a contiguous BF16 [M, H] tensor")
    if m:
        ids = topk_ids.contiguous().int().view(-1)
        map_ids = expert_map is not None
        if map_ids:
            emap = expert_map.contiguous().int().view(-1)
            global_E = int(expert_map.shape[0])
        else:
            emap = ids
            global_E = 1
        s = shared if shared is not None else out
        _run_compiled(compile_reduce_masked(with_shared=shared is not None, map_ids=map_ids),
                      parts.view(-1), s.view(-1), out.view(-1), ids, emap, m, global_E,
                      torch.cuda.current_stream())
    return out
