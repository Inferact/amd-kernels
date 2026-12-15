# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank byte preservation across page boundaries and graph replay."""

import time
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from amd_kernels.attention.dcp8_context_gather_mla_idx import DcpContextGather
from amd_kernels.attention.dcp8_context_gather_mla_idx.reference import (
    context_gather_reference,
)
from tests.multi_gpu8 import run_on_8_gpus


def worker(rank, errors, measure=None, requested_lengths=None, layouts=None, query_lengths=None,
           padded_pages=False, validate=True):
    device = torch.device("cuda", rank)
    for size, dev in ((2**32, device), (4096, torch.device("cuda", (rank + 1) % 8))):
        try:
            DcpContextGather(size, dist.group.WORLD, rank, dev)
        except ValueError:
            pass
        else:
            errors.append(f"rank {rank}: invalid allocation accepted")
    if layouts is None:
        layouts = ((576, False), (656, False), (576, True), (656, True))
    for width, tiled in layouts:
        index_width = 64 if tiled else 128
        lengths = torch.tensor([1, 63, 64, 65, 511, 512, 513, 2048]
                               if requested_lengths is None else requested_lengths, dtype=torch.int32)
        if query_lengths is not None:
            if len(query_lengths) != lengths.numel() or any(
                q < 0 or q > n for q, n in zip(query_lengths, lengths.tolist(), strict=True)
            ):
                raise ValueError("query lengths must match requests and lie within sequence lengths")
            queries = torch.tensor([0, *query_lengths], dtype=torch.int32).cumsum(0).int()
        elif requested_lengths is None:
            queries = torch.tensor([0, 1, 3, 3, 4, 7, 8, 9, 17], dtype=torch.int32)
        else:
            queries = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.clamp(max=8).cumsum(0))).int()
        pages = (int(lengths.max()) + 511) // 512
        blocks = lengths.numel() * pages
        gen = torch.Generator().manual_seed(19)
        mla_rows = 128 if width == 656 and tiled else 64
        mla = [torch.randint(256, (blocks, mla_rows, width), dtype=torch.uint8, generator=gen) for _ in range(8)]
        index = [torch.randint(256, (blocks, 64, index_width + 4), dtype=torch.uint8, generator=gen) for _ in range(8)]
        tables = [torch.arange(blocks, dtype=torch.int32).flip(0).reshape(-1, pages) for _ in range(8)]
        destination_stride = max(40, (int(lengths.max()) + 63) // 64 + 1)
        dst = (torch.arange(lengths.numel(), dtype=torch.int32) * destination_stride + 1).reshape(-1, 1)
        total_pages = destination_stride * lengths.numel()
        offset = total_pages * 64 * width
        nbytes = offset + total_pages * 64 * (index_width + 4)
        initial = torch.full((nbytes,), 0xA5, dtype=torch.uint8)
        expected = context_gather_reference(mla, index, tables, tables, lengths, queries,
                                             dst, initial, offset, index_width, tiled)
        comm = DcpContextGather(nbytes, dist.group.WORLD, rank, device)
        def cache_view(source):
            if not padded_pages:
                return source.to(device)
            shape = source.shape
            cache = torch.empty_strided(shape, (shape[1] * shape[2] + 256, shape[2], 1),
                                       dtype=source.dtype, device=device)
            return cache.copy_(source)

        args = {"mla_cache": cache_view(mla[rank]), "index_cache": cache_view(index[rank]),
                    "mla_block_table": tables[rank].to(device), "index_block_table": tables[rank].to(device),
                    "seq_lens": lengths.to(device), "query_start_loc": queries.to(device),
                    "dst_block_table": dst.to(device), "max_local_pages": pages, "dst_index_offset": offset,
                    "index_row_bytes": index_width, "tiled_fp4": tiled}
        for invalid in ({"seq_lens": args["seq_lens"].to(torch.int64)},
                        {"index_row_bytes": 17}, {"dst_index_offset": nbytes},
                        {"max_local_pages": pages + 1},
                        {"mla_cache": args["mla_cache"][:, :, ::2]},
                        {"index_cache": args["index_cache"][:, ::2, :]}):
            try:
                comm.gather(**(args | invalid))
            except ValueError:
                pass
            else:
                errors.append(f"rank {rank}: invalid input accepted: {list(invalid)}")
        for key in ("mla_cache", "index_cache"):
            cache = args[key]
            shifted = torch.empty(cache.numel() + 1, dtype=cache.dtype, device=device)[1:].view_as(cache)
            stride = (cache.stride(0) + 1, *cache.stride()[1:])
            padded = torch.empty_strided(cache.shape, stride, dtype=cache.dtype, device=device)
            for invalid_cache in (shifted, padded, cache[:, :63]):
                with pytest.raises(ValueError):
                    comm.gather(**(args | {key: invalid_cache, "max_local_pages": 0}))
        with patch("amd_kernels.attention.dcp8_context_gather_mla_idx.comm._push_kernel") as push:
            comm.gather(**(args | {"max_local_pages": -1, "validate": False}))
            push.assert_not_called()
        args["validate"] = validate
        comm.data.copy_(initial)
        comm.gather(**args)
        observed = comm.data.clone()
        torch.cuda.synchronize()
        if not torch.equal(observed.cpu(), expected):
            errors.append(f"rank {rank}, width {width}, tiled {tiled}: eager bytes differ")
        comm.barrier()
        torch.cuda.synchronize()
        # The communicator passes byte strides even when callers expose typed
        # storage. Reuse the warm specialization, including block-major padding.
        comm.data.copy_(initial)
        comm.gather(**(args | {"mla_cache": args["mla_cache"].view(torch.int32),
                              "index_cache": args["index_cache"].view(torch.int32)}))
        observed.copy_(comm.data)
        torch.cuda.synchronize()
        if not torch.equal(observed.cpu(), expected):
            errors.append(f"rank {rank}, width {width}, tiled {tiled}: typed storage bytes differ")
        comm.barrier()
        torch.cuda.synchronize()
        # Warm compilation must not bypass checks on changing call metadata.
        for invalid in ({"seq_lens": args["seq_lens"].to(torch.int64)},
                        {"max_local_pages": pages + 1},
                        {"mla_cache": args["mla_cache"][:, :, ::2]}):
            try:
                comm.gather(**(args | invalid | {"validate": True}))
            except ValueError:
                pass
            else:
                errors.append(f"rank {rank}: invalid warm input accepted: {list(invalid)}")
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream())
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with patch("flydsl.compiler.compile", side_effect=AssertionError("compile after warmup")), \
                torch.cuda.graph(graph, stream=stream):
            comm.gather(**args)
            observed.copy_(comm.data)
        for epoch in range(1, 33 if measure is None else 4):
            comm.data.copy_(initial)
            torch.cuda.synchronize()
            dist.barrier()
            # Change the data every epoch; a stale workspace cannot satisfy the consumer.
            args["mla_cache"].bitwise_xor_(epoch)
            args["index_cache"].bitwise_xor_(epoch)
            for tensor in mla + index:
                tensor.bitwise_xor_(epoch)
            expected = context_gather_reference(mla, index, tables, tables, lengths, queries,
                                                 dst, initial, offset, index_width, tiled)
            if rank == epoch % 8:
                time.sleep(0.01)
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(observed.cpu(), expected):
                errors.append(f"rank {rank}, width {width}, tiled {tiled}: replay bytes differ")
        if measure is not None:
            measure(rank, errors, comm, args, lengths, queries, tables, dst, expected)
        del graph
        comm.close()
        comm.close()
        try:
            comm.barrier()
        except RuntimeError:
            pass
        else:
            errors.append(f"rank {rank}: closed communicator accepted a barrier")


def test_context_gather():
    run_on_8_gpus(worker)


def test_context_gather_padded_pages():
    run_on_8_gpus(worker, None, None, None, None, True)


def test_context_gather_prevalidated():
    run_on_8_gpus(worker, None, None, None, None, False, False)


def test_context_gather_prevalidated_padded_pages():
    run_on_8_gpus(worker, None, None, None, None, True, False)


def _check_cpu_backend(rank, errors):
    for backend in ("cpu:gloo", "cpu:gloo,cuda:nccl"):
        group = dist.new_group(backend=backend)
        try:
            comm = DcpContextGather(4096, group, rank, torch.device("cuda", rank))
            comm.close()
        finally:
            dist.destroy_process_group(group)


def test_explicit_cpu_gloo_backend():
    run_on_8_gpus(_check_cpu_backend)


def test_reject_gpu_group_before_allocation():
    with patch.object(dist, "get_backend_config", return_value="cuda:nccl"), pytest.raises(ValueError, match="Gloo"):
        DcpContextGather(4096, object(), 0, torch.device("cuda", 0))


def test_peer_cleanup_on_agreement_error():
    from amd_kernels.common.mono import peer

    with (
        patch("aiter.ops.flydsl.quick_allreduce_int4_ipc.UncachedIpcHeap") as heap,
        patch.object(torch, "as_tensor"),
        patch.object(peer, "tp_agree", side_effect=RuntimeError("agreement failed")),
    ):
        heap.alloc_uncached.return_value = 4096
        heap.gather_object_list_via_broadcast.return_value = [b"local", b"peer"]
        heap.open_mem_handle.return_value = 8192
        with pytest.raises(RuntimeError, match="agreement failed"):
            peer.PeerBuffer(256, object(), 0, 2, torch.device("cuda", 0))
        heap.close_mem_handle.assert_called_once_with(8192)
        heap.free_device_mem.assert_called_once_with(4096)
