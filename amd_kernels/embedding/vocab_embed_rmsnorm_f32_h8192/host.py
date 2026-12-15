# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile cache and entry of the fp32 vocabulary lookup + input RMSNorm."""
import struct

import torch
from amd_kernels.warm_up import entry

from .kernel import H, compile_vocab_embed_rmsnorm


def _run_compiled(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def _eps_bits(eps):
    return struct.unpack("<i", struct.pack("<f", eps))[0]


class VocabTable:
    """Where the rows live: one replicated fp32 table ``[V, 8192]`` (``VocabTable(table)``), or the eight equal
    contiguous fp32 vocabulary shards of a TP group read in place over xGMI (``VocabTable.map_shards``, collective;
    the shards stay alive and unchanged until ``close``)."""

    def __init__(self, table=None):
        self.opened, self.group = [], None
        if table is not None:
            assert table.ndim == 2 and table.shape[1] == H and table.dtype == torch.float32 and table.is_contiguous()
            self.table, self.ranks, self.shard_vocab = table, 1, table.shape[0]
            self.base, self.device = table.data_ptr(), table.device
            assert self.shard_vocab < 2**31

    @classmethod
    def map_shards(cls, shard, rank, group):
        """Map every rank's shard (every rank of ``group``, same order, CPU group, before graph capture)."""
        import torch.distributed as dist

        from . import ipc

        assert dist.get_world_size(group) == 8
        assert shard.ndim == 2 and shard.shape[1] == H and shard.dtype == torch.float32 and shard.is_contiguous()
        self = cls()
        self.table, self.ranks, self.shard_vocab, self.device, self.group = shard, 8, shard.shape[0], shard.device, group
        assert self.shard_vocab * 8 < 2**31
        done = torch.empty(ipc.GROUPS, dtype=torch.int32, device=shard.device)
        _run_compiled(ipc.compile_publish(), done, torch.cuda.current_stream())
        base, handle = ipc.alloc_handle(shard.data_ptr())
        torch.cuda.synchronize(shard.device)
        every = ipc.exchange((handle, shard.data_ptr() - base, self.shard_vocab), rank, group)
        if any(v[2] != self.shard_vocab for v in every):
            raise ValueError("unequal vocabulary shards")
        ptrs = []
        for r, (raw, offset, _) in enumerate(every):
            if r == rank:
                ptrs.append(shard.data_ptr())
            else:
                p = ipc.open_handle(raw)
                self.opened.append(p)
                ptrs.append(p + offset)
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=shard.device)
        self.base = self.peers.data_ptr()
        torch.cuda.synchronize(shard.device)
        dist.barrier(group=group)
        return self

    def close(self):
        """Collective for mapped shards: after every lookup that reads them completed."""
        if self.group is None:
            return
        import torch.distributed as dist

        from . import ipc

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        for p in self.opened:
            ipc.close_handle(p)
        self.opened.clear()


def _vocab_embed_rmsnorm(ids, table: VocabTable, weight, eps, *, residual=None, out=None):
    assert ids.ndim == 1 and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)
    assert weight.shape == (H,) and weight.dtype == torch.float32 and weight.is_contiguous()
    m = ids.numel()
    dev = ids.device
    residual = torch.empty((m, H), dtype=torch.float32, device=dev) if residual is None else residual
    out = torch.empty((m, H), dtype=torch.bfloat16, device=dev) if out is None else out
    assert residual.shape == (m, H) and residual.dtype == torch.float32 and residual.is_contiguous()
    assert out.shape == (m, H) and out.dtype == torch.bfloat16 and out.is_contiguous()
    if m:
        exe = compile_vocab_embed_rmsnorm(32 if ids.dtype == torch.int32 else 64, table.ranks)
        _run_compiled(exe, m, ids.data_ptr(), table.base, weight.data_ptr(), residual.data_ptr(), out.data_ptr(),
                      table.shard_vocab, _eps_bits(eps), torch.cuda.current_stream())
    return residual, out


def _mode(ids, table, *a, **kw):
    return ids.dtype, table.ranks


def _inputs(mode, n, ids, table, weight, eps, **kw):
    return (torch.zeros(n, dtype=ids.dtype, device=ids.device), table, weight, eps), {}


vocab_embed_rmsnorm = entry("embedding/vocab_embed_rmsnorm_f32_h8192", mode=_mode, sizes=lambda mode: (1,),
                            inputs=_inputs)(_vocab_embed_rmsnorm)
vocab_embed_rmsnorm.__doc__ = """``table`` rows of ``ids`` as the fp32 residual ``[m, 8192]`` and their RMSNorm with
fp32 ``weight`` as bf16 ``[m, 8192]`` in one launch (``reference.py``); ``residual`` / ``out`` may be the caller's
buffers. CUDA-graph safe."""


def warmup_vocab_embed_rmsnorm(table: VocabTable, weight, eps) -> None:
    """Compile both id widths of the table's layout before graph capture."""
    for dtype in (torch.int32, torch.int64):
        _vocab_embed_rmsnorm(torch.zeros(1, dtype=dtype, device=table.device), table, weight, eps)
