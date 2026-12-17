# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Tensor-parallel routed experts of decode steps (17-64 tokens) in two launches: the deterministic sort of the routes
over all 256 experts (``kernel.compile_sort_tp``), then GEMM1, GEMM2 and the combine with every exchange inside
(``kernel.compile_tp_fused``). Every rank of the group holds every expert's W1 columns ``r I / tp ..`` and W2 rows ``r
H / tp ..`` (``ExpertWeights``-style views of the per-rank tensors vLLM's tensor-parallel experts hold) and ends with
the whole output rows. One ``TensorParallelExperts`` per process serves every layer (a collective to create)."""

import ctypes
import struct

import torch
import torch.distributed as dist

from amd_kernels.common import hip_runtime as ops
from amd_kernels.common.tensor_shim import _run_compiled

from .ipc import alloc_pool, exchange, hip, open_pool
from .kernel import (H, I, LOC_ERR, LOC_WORDS, TOPK, TP_BM, TP_CTL, TP_E, TP_MAX_TOKENS, TP_POOL, compile_sort_tp,
                     compile_tp_fused, max_blocks)

MIN_TOKENS = 1
MAX_TOKENS = TP_MAX_TOKENS


def _eps_bits(eps: float) -> int:
    return struct.unpack("<i", struct.pack("<f", eps))[0]


class TensorParallelExperts:
    """One rank's pool (intermediate rows, square-sum partials, landing rows) and control words, mapped on every rank
    of ``group``; scratch for one call at a time per device."""

    def __init__(self, rank: int, world: int, group, device: torch.device):
        assert world in (2, 4, 8)
        self.rank, self.world, self.device, self.group = rank, world, device, group
        ptr, handle = alloc_pool(TP_POOL, device)
        ctl_ptr, ctl_handle = ops.allocate_shared_buffer_and_handle(TP_CTL)
        with torch.cuda.device(device):
            rc = hip().hipMemset(ctypes.c_void_p(ctl_ptr), 0, TP_CTL)
        assert rc == 0, f"hipMemset(ctl) failed: {rc}"
        peers = exchange((handle, ctl_handle), rank, world, group)
        pools = [ptr if r == rank else open_pool(h, device) for r, (h, _) in enumerate(peers)]
        ctls = [ctl_ptr if r == rank else ops.open_mem_handle(h) for r, (_, h) in enumerate(peers)]
        self.pool_addrs = pools + [0] * (8 - world)
        self.ctl_addrs = ctls + [0] * (8 - world)
        self._ctl = ctl_ptr
        nb = max_blocks(MAX_TOKENS, TP_BM, TP_E)
        self.ids = torch.empty(nb * TP_BM, dtype=torch.int32, device=device)
        self.wts = torch.empty(nb * TP_BM, dtype=torch.float32, device=device)
        self.eids = torch.empty(nb, dtype=torch.int32, device=device)
        self.nv = torch.empty(1, dtype=torch.int32, device=device)
        self.slots = torch.empty(MAX_TOKENS * TOPK * (H // world), dtype=torch.bfloat16, device=device)
        self._dummy = torch.zeros(8, dtype=torch.bfloat16, device=device)
        # this rank's call epoch, sticky error and last-arriver counts (``kernel.LOC_*``)
        self.loc = torch.zeros(LOC_WORDS, dtype=torch.int32, device=device)
        # ``poll_errors``: the last landed asynchronous copy of the sticky error word
        self._err_host = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._err_event = torch.cuda.Event()
        self._err_pending = False
        self._err_seen = 0
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def clear_errors(self) -> None:
        """A collective: clears the sticky error once the host handled it (the readiness words carry the call's
        epoch, so a failed call leaves nothing else behind)."""
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.loc[LOC_ERR] = 0
        torch.cuda.synchronize(self.device)
        self._err_pending, self._err_seen = False, 0
        dist.barrier(group=self.group)

    def poll_errors(self) -> int:
        """``errors`` without a host sync, for polling every step: the count from the last asynchronous copy that
        has landed (0 until one has), then the next copy starts on the current stream. Does nothing while a graph is
        captured (graph replays never reach the host, so a caller polls between them)."""
        if torch.cuda.is_current_stream_capturing():
            return self._err_seen
        if self._err_pending and self._err_event.query():
            self._err_pending = False
            self._err_seen = int(self._err_host[0])
        if not self._err_pending:
            self._err_host.copy_(self.loc[LOC_ERR:LOC_ERR + 1], non_blocking=True)
            self._err_event.record()
            self._err_pending = True
        return self._err_seen

    def errors(self) -> int:
        """The sticky error count since the last ``clear_errors``: waits past their deadline and routing hashes
        that differed between ranks (0 when healthy). Host sync."""
        return int(self.loc[LOC_ERR].item())

    def __call__(self, x_codes, x_scales, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, norm_scale, eps, *,
                 shared=None, shared_scale=None, out=None):
        """The whole routed output rows ``[m, 8192]`` bf16 of this step's ``m`` tokens on every rank (each route
        normalized with its expert's scale and weighted, summed over the top-8), plus with ``shared`` the shared
        expert's normed rows (``shared``: this rank's columns ``[m, 8192 / tp]`` bf16, ``shared_scale`` fp32 [8192]).
        ``x_codes`` / ``x_scales``: MXFP8 rows ``[m, 8192]`` / ``[m, 256]``; ``w1`` ``[256, 4096 / tp, 4096]`` and
        ``w2`` ``[256, 8192 / tp, 2048]`` packed FP4 with their e8m0 scales, in AITER's shuffled layouts per rank;
        ``topk_ids`` ``[m, 8]`` int32 global ids (identical on every rank), ``topk_weights`` fp32; ``norm_scale`` fp32
        ``[256, 8192]``. Every rank calls it with the same ``m``."""
        m = x_codes.shape[0]
        assert MIN_TOKENS <= m <= MAX_TOKENS and topk_ids.shape == (m, TOPK)
        tp = self.world
        assert w1.shape[0] == TP_E and w1.shape[1] * tp == I and w2.shape[1] * tp == H
        if out is None:
            out = torch.empty((m, H), dtype=torch.bfloat16, device=x_codes.device)
        stream = torch.cuda.current_stream()
        tid = topk_ids.contiguous().view(-1)
        tw = topk_weights.contiguous().float().view(-1)
        has_shared = shared is not None
        sh = shared.contiguous().view(-1) if has_shared else self._dummy
        shs = shared_scale.contiguous().view(-1) if has_shared else self._dummy
        _run_compiled(compile_sort_tp(max_tokens=MAX_TOKENS, peers=tp, shared=has_shared), tid, tw, self.ids,
                      self.wts, self.eids, self.nv, sh, m, self.rank, *self.pool_addrs, *self.ctl_addrs, stream)
        nmb = max_blocks(m, TP_BM, TP_E)
        u8 = torch.uint8
        _run_compiled(compile_tp_fused(peers=tp, shared=has_shared),
                      x_codes.view(u8).view(-1),
                      x_scales.view(u8).view(-1), w1.view(u8).view(-1), w1_scale.view(u8).view(-1),
                      w2.view(u8).view(-1), w2_scale.view(u8).view(-1), self.slots, sh, shs, out.view(-1), tid, tw,
                      norm_scale.contiguous().view(-1), self.ids, self.wts, self.eids, self.nv, self.loc, m, nmb,
                      _eps_bits(eps), self.rank, *self.pool_addrs, *self.ctl_addrs, stream)
        return out

    def warm_up(self, w1, w1_scale, w2, w2_scale, norm_scale, shared_scale=None) -> None:
        """A collective before graph capture: compiles both launches (with and without the shared term) on a call
        nobody routes."""
        dev = self.device
        ids = torch.full((1, TOPK), -1, dtype=torch.int32, device=dev)
        tw = torch.zeros((1, TOPK), dtype=torch.float32, device=dev)
        codes = torch.zeros((1, H), dtype=torch.uint8, device=dev)
        scales = torch.full((1, H // 32), 127, dtype=torch.uint8, device=dev)
        self(codes, scales, w1, w1_scale, w2, w2_scale, tw, ids, norm_scale, 1e-6)
        if shared_scale is not None:
            sh = torch.zeros((1, H // self.world), dtype=torch.bfloat16, device=dev)
            self(codes, scales, w1, w1_scale, w2, w2_scale, tw, ids, norm_scale, 1e-6, shared=sh,
                 shared_scale=shared_scale)
        torch.cuda.synchronize(dev)
        dist.barrier(group=self.group)
