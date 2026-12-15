# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Communicator, workspace and entry of the vocabulary-sharded synthetic rejection sampler (8 ranks)."""

import functools

import torch

from amd_kernels.common.rank8_comm import Rank8Comm
from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.warm_up import entry

from . import kernel as _kernel
from .reference import V, VS

MAX_REQS = _kernel.MAX_REQS
SMAX = _kernel.SMAX


class ShardedSamplerComm:
    """The peer blocks, epoch counters and workspace of one 8-rank group: a collective, build it on every rank before
    graph capture (``make_comm``) and call ``rejection_sample_sharded`` on every rank in the same order."""

    def __init__(self, rank: int, group, device):
        self.rank = rank
        self.comm = Rank8Comm(rank, group, device, _kernel.BLOCK_BYTES, counters=2 * MAX_REQS)
        self.device = self.comm.device
        self.ws = torch.zeros(_kernel.FUSED_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)


def make_comm(rank: int, group, device) -> ShardedSamplerComm:
    return ShardedSamplerComm(rank, group, device)


@functools.cache
def _stats_exe(draft_full: bool):
    return _kernel.compile_stats(draft_full)


@functools.cache
def _gumbel_exe(draft_full: bool):
    return _kernel.compile_gumbel(draft_full)


@functools.cache
def _fused_exe(draft_full: bool):
    return _kernel.compile_fused(draft_full)


def _rejection_sample_sharded(comm: ShardedSamplerComm, logits, draft_logits, draft_sampled, pos, cu_num_logits,
                              idx_mapping, temperature, draft_temperature, seed, rates, sampled=None,
                              num_sampled=None, fused: bool = True):
    b = idx_mapping.shape[0]
    dev = logits.device
    s = draft_logits.shape[1]
    assert logits.dtype == torch.bfloat16 and logits.dim() == 2 and logits.shape[1] == VS and logits.is_contiguous()
    assert draft_logits.dtype == torch.bfloat16 and draft_logits.dim() == 3 and draft_logits.shape[2] in (V, VS)
    assert draft_logits.is_contiguous() and 1 <= s <= SMAX and rates.numel() >= s
    assert draft_sampled.dtype == torch.int64 and pos.dtype == torch.int64 and cu_num_logits.dtype == torch.int32
    assert idx_mapping.dtype == torch.int32 and temperature.dtype == torch.float32 and seed.dtype == torch.int64
    assert draft_temperature.dtype == torch.float32 and rates.dtype == torch.float32
    assert 1 <= b <= MAX_REQS and dev == comm.device
    if sampled is None:
        sampled = torch.empty(b, s + 1, dtype=torch.int64, device=dev)
    if num_sampled is None:
        num_sampled = torch.empty(b, dtype=torch.int32, device=dev)
    draft_full = draft_logits.shape[2] == V
    stream = torch.cuda.current_stream(dev)
    grid = _kernel.NCH * 8 * ((b + 7) // 8)
    c = comm.comm
    common = (logits.data_ptr(), draft_logits.data_ptr(), draft_sampled.data_ptr(), pos.data_ptr(),
              cu_num_logits.data_ptr(), idx_mapping.data_ptr(), temperature.data_ptr(), draft_temperature.data_ptr(),
              seed.data_ptr(), rates.data_ptr(), comm.ws.data_ptr(), c.ctr.data_ptr())
    if fused:
        _run_compiled(_fused_exe(draft_full), *common, sampled.data_ptr(), num_sampled.data_ptr(), b, s, comm.rank,
                      *c.rot, grid, stream)
        return sampled, num_sampled
    _run_compiled(_stats_exe(draft_full), *common, b, s, comm.rank, *c.rot, grid, stream)
    _run_compiled(_gumbel_exe(draft_full), *common, sampled.data_ptr(), num_sampled.data_ptr(), b, s, comm.rank,
                  *c.rot, grid, stream)
    return sampled, num_sampled


def _mode(comm, logits, draft_logits, *args, fused=True, **kwargs):
    return draft_logits.shape[2] == V, fused


def _sizes(mode):
    return (1,)


def _zeros_args(dev, draft_full):
    z = torch.zeros
    return (z(2, VS, dtype=torch.bfloat16, device=dev),
            z(1, 1, V if draft_full else VS, dtype=torch.bfloat16, device=dev),
            torch.full((2,), -1, dtype=torch.int64, device=dev), z(2, dtype=torch.int64, device=dev),
            torch.tensor([0, 2], dtype=torch.int32, device=dev), z(1, dtype=torch.int32, device=dev),
            torch.ones(1, dtype=torch.float32, device=dev), torch.ones(1, dtype=torch.float32, device=dev),
            z(1, dtype=torch.int64, device=dev), z(1, dtype=torch.float32, device=dev))


def _inputs(mode, n, comm, logits, draft_logits, *args, **kwargs):
    """One request of zeros; the warm-up only compiles (nothing launches, so no peer is involved)."""
    return (comm, *_zeros_args(logits.device, mode[0])), {"fused": mode[1]}


rejection_sample_sharded = entry("sampling/rejection_synthetic_sharded_v262144_ranks8", mode=_mode, sizes=_sizes,
                                 inputs=_inputs)(_rejection_sample_sharded)
rejection_sample_sharded.__doc__ = """Synthetic rejection sampling over the 8 vocabulary shards (``reference.py``),
a collective of the 8 ranks of ``comm``: ``logits`` bf16 [M, 32768] (this rank's shard of the raw lm_head output),
``draft_logits`` bf16 [R, S, 262144 or 32768], int64 ``draft_sampled`` / ``pos`` [M], int32 ``cu_num_logits`` [B + 1]
and ``idx_mapping`` [B], fp32 ``temperature`` / ``draft_temperature`` [R], int64 ``seed`` [R], fp32 ``rates`` [S].
Returns int64 ``sampled`` [B, S + 1] and int32 ``num_sampled`` [B], the same on every rank. CUDA-graph safe."""


def warmup_rejection_sample_sharded(comm: ShardedSamplerComm, draft_full: bool = True) -> None:
    """Compile both launches of a draft-cache width and run one call (a collective: every rank calls it), before
    graph capture."""
    rejection_sample_sharded(comm, *_zeros_args(comm.device, draft_full))
    torch.cuda.synchronize(comm.device)
