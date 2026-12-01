# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank byte preservation across page boundaries and graph replay."""

import statistics
from unittest.mock import patch

import torch
import torch.distributed as dist

from amd_kernels.attention.dcp8_context_gather_mla_idx import DcpContextGather
from amd_kernels.attention.dcp8_context_gather_mla_idx.reference import (
    context_gather_reference,
)
from tests.multi_gpu8 import run_on_8_gpus


def worker(rank, errors, benchmark=False):
    device = torch.device("cuda", rank)
    for width, tiled in ((576, False), (656, False), (576, True)):
        index_width = 64 if tiled else 128
        lengths = torch.tensor([1, 63, 64, 65, 511, 512, 513, 2048], dtype=torch.int32)
        queries = torch.tensor([0, 1, 3, 3, 4, 7, 8, 9, 17], dtype=torch.int32)
        pages = 4
        blocks = lengths.numel() * pages
        gen = torch.Generator().manual_seed(19)
        mla = [torch.randint(256, (blocks, 64, width), dtype=torch.uint8, generator=gen) for _ in range(8)]
        index = [torch.randint(256, (blocks, 64, index_width + 4), dtype=torch.uint8, generator=gen) for _ in range(8)]
        tables = [torch.arange(blocks, dtype=torch.int32).flip(0).reshape(-1, pages) for _ in range(8)]
        dst = (torch.arange(lengths.numel(), dtype=torch.int32) * 40 + 1).reshape(-1, 1)
        total_pages = 40 * lengths.numel()
        offset = total_pages * 64 * width
        nbytes = offset + total_pages * 64 * (index_width + 4)
        initial = torch.full((nbytes,), 0xA5, dtype=torch.uint8)
        expected = context_gather_reference(mla, index, tables, tables, lengths, queries,
                                             dst, initial, offset, index_width, tiled)
        comm = DcpContextGather(nbytes, dist.group.WORLD, rank, device)
        args = {"mla_cache": mla[rank].to(device), "index_cache": index[rank].to(device),
                    "mla_block_table": tables[rank].to(device), "index_block_table": tables[rank].to(device),
                    "seq_lens": lengths.to(device), "query_start_loc": queries.to(device),
                    "dst_block_table": dst.to(device), "max_local_pages": pages, "dst_index_offset": offset,
                    "index_row_bytes": index_width, "tiled_fp4": tiled}
        for invalid in ({"seq_lens": args["seq_lens"].to(torch.int64)},
                        {"index_row_bytes": 17}, {"dst_index_offset": nbytes},
                        {"max_local_pages": pages + 1}):
            try:
                comm.gather(**(args | invalid))
            except ValueError:
                pass
            else:
                errors.append(f"rank {rank}: invalid input accepted: {list(invalid)}")
        comm.data.copy_(initial)
        comm.gather(**args)
        comm.barrier()
        torch.cuda.synchronize()
        if not torch.equal(comm.data.cpu(), expected):
            errors.append(f"rank {rank}, width {width}, tiled {tiled}: eager bytes differ")
        stream = torch.cuda.Stream(device)
        stream.wait_stream(torch.cuda.current_stream())
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with patch("flydsl.compiler.compile", side_effect=AssertionError("compile after warmup")), \
                torch.cuda.graph(graph, stream=stream):
            comm.gather(**args)
            comm.barrier()
        for _ in range(3):
            comm.data.copy_(initial)
            torch.cuda.synchronize()
            dist.barrier()
            graph.replay()
            torch.cuda.synchronize()
            if not torch.equal(comm.data.cpu(), expected):
                errors.append(f"rank {rank}, width {width}, tiled {tiled}: replay bytes differ")
        if benchmark:
            samples = []
            for _ in range(20):
                dist.barrier()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 100)
            gathered = [None] * 8
            dist.all_gather_object(gathered, samples)
            if rank == 0:
                maxima = [max(s[i] for s in gathered) for i in range(20)]
                print(f"width={width} tiled={tiled} max_rank_p50_us={statistics.median(maxima):.2f}", flush=True)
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
