# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host communicator for the DCP8 direct context gather."""

import functools

import torch
import torch.distributed as dist

from amd_kernels.common.mono.peer import PeerBuffer
from amd_kernels.common.tensor_shim import _run_compiled

from .kernel import DATA_OFF, WORLD, compile_context_push, compile_exchange_barrier

_exchange_barrier = functools.cache(compile_exchange_barrier)


@functools.cache
def _push_kernel(mla_row_bytes, index_row_bytes, index_scale_bytes, tiled_fp4):
    return compile_context_push(
        mla_row_bytes,
        index_row_bytes,
        index_scale_bytes,
        synchronize=True,
        tiled_fp4=tiled_fp4,
    )


class DcpContextGather:
    """One uncached workspace per rank, directly writable by every peer."""

    def __init__(self, nbytes: int, group, rank: int, device: torch.device):
        if dist.get_world_size(group) != WORLD or rank != dist.get_rank(group):
            raise ValueError("context gather requires eight ranks and the group-local rank")
        if nbytes <= 0 or nbytes % 16 or nbytes >= 2**32:
            raise ValueError("workspace size must be positive, 16-byte aligned and below 4 GiB")
        self.rank = rank
        self.group = group
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("context gather requires a CUDA/ROCm device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.index != torch.cuda.current_device():
            raise ValueError("communicator device must match the current HIP device")
        self._closed = False
        self.nbytes = nbytes
        self.peer = PeerBuffer(DATA_OFF + nbytes, group, rank, WORLD, self.device)
        self.data = self.peer.bytes[DATA_OFF:]
        self.data_ptrs = self.peer.addresses + DATA_OFF
        self.exchange_epoch = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.state = torch.zeros(2, dtype=torch.int32, device=self.device)
        # PeerBuffer memory is not guaranteed zeroed.  Only flags require an
        # initial value; data rows are fully populated before consumption.
        self.peer.bytes[:DATA_OFF].zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=group)

    def gather(
        self,
        *,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        dst_block_table: torch.Tensor,
        max_local_pages: int,
        dst_index_offset: int,
        index_row_bytes: int,
        tiled_fp4: bool = False,
    ) -> None:
        if self._closed:
            raise RuntimeError("context gather communicator closed")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("communicator device must match the current HIP device")
        tensors = (mla_cache, index_cache, mla_block_table, index_block_table,
                   seq_lens, query_start_loc, dst_block_table)
        if any(t.device != self.device for t in tensors):
            raise ValueError("all gather tensors must be on the communicator device")
        for table in (mla_block_table, index_block_table, dst_block_table):
            if table.dtype != torch.int32 or table.ndim != 2 or table.stride(1) != 1:
                raise ValueError("block tables must be int32 matrices with contiguous rows")
            if table.shape[0] < seq_lens.numel():
                raise ValueError("block table has fewer rows than requests")
        for vector in (seq_lens, query_start_loc):
            if vector.dtype != torch.int32 or vector.ndim != 1 or not vector.is_contiguous():
                raise ValueError("lengths and query offsets must be contiguous int32 vectors")
        if query_start_loc.numel() != seq_lens.numel() + 1:
            raise ValueError("query offsets must have one more entry than sequence lengths")
        if max_local_pages < 0 or not 0 < dst_index_offset < self.nbytes or dst_index_offset % 16:
            raise ValueError("invalid page bound or workspace split")
        # Block-major pools interleave layers between pages; kernels consume
        # stride(0) explicitly, but each page's rows must remain packed.
        if any(t.ndim != 3 or t.stride(2) != 1 or t.stride(1) != t.shape[2]
               or t.stride(0) < t.shape[1] * t.shape[2]
               for t in (mla_cache, index_cache)):
            raise ValueError("caches must have packed rows and non-overlapping page strides")
        if not max_local_pages or not seq_lens.numel():
            return
        mla_u8 = mla_cache.view(torch.uint8)
        index_u8 = index_cache.view(torch.uint8)
        if mla_u8.shape[1] == 0 or mla_u8.shape[1] % 64 or index_u8.shape[1] != 64:
            raise ValueError("MLA blocks must contain whole 64-row pages; index blocks have 64 rows")
        index_scale_bytes = index_u8.shape[-1] - index_row_bytes
        if (mla_u8.shape[-1] <= 0 or mla_u8.shape[-1] % 16 or
                index_row_bytes <= 0 or index_row_bytes % 16 or index_scale_bytes != 4 or
                (tiled_fp4 and index_row_bytes != 64)):
            raise ValueError("unsupported MLA/index row layout")
        if (mla_block_table.shape[1] * (mla_u8.shape[1] // 64) < max_local_pages or
                index_block_table.shape[1] < max_local_pages or dst_block_table.shape[1] < 1):
            raise ValueError("block tables do not cover the requested page bound")
        kernel = _push_kernel(
            mla_u8.shape[-1], index_row_bytes, index_scale_bytes, tiled_fp4
        )
        _run_compiled(
            kernel,
            mla_u8.data_ptr(),
            mla_u8.stride(0),
            mla_u8.shape[1] // 64,
            mla_block_table.data_ptr(),
            mla_block_table.stride(0),
            index_u8.data_ptr(),
            index_u8.stride(0),
            index_block_table.data_ptr(),
            index_block_table.stride(0),
            seq_lens.data_ptr(),
            query_start_loc.data_ptr(),
            dst_block_table.data_ptr(),
            dst_block_table.stride(0),
            *self.peer.host_addresses,
            self.nbytes,
            dst_index_offset,
            self.rank,
            max_local_pages,
            seq_lens.numel(),
            self.state.data_ptr(),
            torch.cuda.current_stream(self.device),
        )

    def barrier(self) -> None:
        if self._closed:
            raise RuntimeError("context gather communicator closed")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("communicator device must match the current HIP device")
        _run_compiled(
            _exchange_barrier(),
            *self.peer.host_addresses,
            self.rank,
            self.exchange_epoch.data_ptr(),
            torch.cuda.current_stream(self.device),
        )

    def close(self) -> None:
        if self._closed:
            return
        if self.device.index != torch.cuda.current_device():
            raise ValueError("communicator device must match the current HIP device")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.peer.close()
        self.data = None
        self.data_ptrs = None
        self._closed = True
