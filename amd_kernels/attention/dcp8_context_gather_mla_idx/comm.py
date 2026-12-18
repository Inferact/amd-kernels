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
    # These are specialization constants. Validate at the existing compile
    # boundary, rather than repeating the same format checks on every layer.
    if (mla_row_bytes <= 0 or mla_row_bytes % 16 or
            index_row_bytes <= 0 or index_row_bytes % 16 or index_scale_bytes != 4 or
            (tiled_fp4 and index_row_bytes != 64)):
        raise ValueError("unsupported MLA/index row layout")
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
        if group is None or "cpu:gloo" not in dist.get_backend_config(group).split(","):
            raise ValueError("context gather requires Gloo for CPU collectives")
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
        try:
            self.data = self.peer.bytes[DATA_OFF:]
            self.data_ptrs = self.peer.addresses + DATA_OFF
            self.exchange_epoch = torch.zeros(1, dtype=torch.int32, device=self.device)
            self.state = torch.zeros(2, dtype=torch.int32, device=self.device)
            # PeerBuffer memory is not guaranteed zeroed.  Only flags require an
            # initial value; data rows are fully populated before consumption.
            self.peer.bytes[:DATA_OFF].zero_()
            torch.cuda.synchronize(self.device)
            dist.barrier(group=group)
        except BaseException:
            self.peer.close()
            raise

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
        validate: bool = True,
    ) -> None:
        """Gather one layer; trusted callers may validate at allocation/batch boundaries.

        With ``validate=False``, the caller must guarantee the same device,
        packed cache rows, int32 tables/vectors and sufficient table/workspace
        capacity for this batch. This does not memoize tensor identities.
        """
        if self._closed:
            raise RuntimeError("context gather communicator closed")
        if validate:
            if self.device.index != torch.cuda.current_device():
                raise ValueError("communicator device must match the current HIP device")
            tensors = (mla_cache, index_cache, mla_block_table, index_block_table,
                       seq_lens, query_start_loc, dst_block_table)
            if any(t.device != self.device for t in tensors):
                raise ValueError("all gather tensors must be on the communicator device")
            num_requests = seq_lens.numel()
            table_shapes = []
            table_strides = []
            for table in (mla_block_table, index_block_table, dst_block_table):
                shape, strides = table.shape, table.stride()
                if table.dtype != torch.int32 or len(shape) != 2 or strides[1] != 1:
                    raise ValueError("block tables must be int32 matrices with contiguous rows")
                if shape[0] < num_requests:
                    raise ValueError("block table has fewer rows than requests")
                table_shapes.append(shape)
                table_strides.append(strides[0])
            for vector in (seq_lens, query_start_loc):
                if vector.dtype != torch.int32 or vector.ndim != 1 or not vector.is_contiguous():
                    raise ValueError("lengths and query offsets must be contiguous int32 vectors")
            if query_start_loc.numel() != num_requests + 1:
                raise ValueError("query offsets must have one more entry than sequence lengths")
            if max_local_pages < 0 or not 0 < dst_index_offset < self.nbytes or dst_index_offset % 16:
                raise ValueError("invalid page bound or workspace split")
            # Block-major pools interleave layers between pages; kernels consume
            # stride(0) explicitly, but each page's rows must remain packed.
            cache_layouts = []
            for cache in (mla_cache, index_cache):
                shape, strides = cache.shape, cache.stride()
                if (len(shape) != 3 or strides[2] != 1 or strides[1] != shape[2]
                        or strides[0] < shape[1] * shape[2]):
                    raise ValueError("caches must have packed rows and non-overlapping page strides")
                itemsize = cache.element_size()
                page_stride = strides[0] * itemsize
                if page_stride % 4 or cache.data_ptr() % 4:
                    raise ValueError("cache pointers and page strides must be 4-byte aligned")
                cache_layouts.append((shape[1], shape[2] * itemsize, page_stride))
            # Kernel addresses and strides are bytes; no dtype view is needed.
            mla_rows, mla_row_bytes, mla_page_stride = cache_layouts[0]
            index_rows, index_bytes, index_page_stride = cache_layouts[1]
            if mla_rows == 0 or mla_rows % 64 or index_rows != 64:
                raise ValueError("MLA blocks must contain whole 64-row pages; index blocks have 64 rows")
            if max_local_pages <= 0 or not num_requests:
                return
            index_scale_bytes = index_bytes - index_row_bytes
            if (table_shapes[0][1] * (mla_rows // 64) < max_local_pages or
                    table_shapes[1][1] < max_local_pages or table_shapes[2][1] < 1):
                raise ValueError("block tables do not cover the requested page bound")
        else:
            num_requests = seq_lens.numel()
            if max_local_pages <= 0 or not num_requests:
                return
            mla_size, index_size = mla_cache.element_size(), index_cache.element_size()
            mla_rows = mla_cache.shape[1]
            mla_row_bytes = mla_cache.shape[2] * mla_size
            mla_page_stride = mla_cache.stride(0) * mla_size
            index_page_stride = index_cache.stride(0) * index_size
            index_scale_bytes = index_cache.shape[2] * index_size - index_row_bytes
            table_strides = (mla_block_table.stride(0), index_block_table.stride(0),
                             dst_block_table.stride(0))
        kernel = _push_kernel(
            mla_row_bytes, index_row_bytes, index_scale_bytes, tiled_fp4
        )
        _run_compiled(
            kernel,
            mla_cache.data_ptr(),
            mla_page_stride,
            mla_rows // 64,
            mla_block_table.data_ptr(),
            table_strides[0],
            index_cache.data_ptr(),
            index_page_stride,
            index_block_table.data_ptr(),
            table_strides[1],
            seq_lens.data_ptr(),
            query_start_loc.data_ptr(),
            dst_block_table.data_ptr(),
            table_strides[2],
            *self.peer.host_addresses,
            self.nbytes,
            dst_index_offset,
            self.rank,
            max_local_pages,
            num_requests,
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
