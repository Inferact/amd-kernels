# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Compile each context layout without executing peer writes."""

from types import SimpleNamespace

import pytest
import torch

from amd_kernels.attention.dcp8_context_gather_mla_idx import DcpContextGather, compile_context_push
from tests import compile_only


@pytest.mark.parametrize("width,index_width,tiled", [
    (576, 128, False), (656, 128, False), (576, 64, True), (656, 64, True),
])
@pytest.mark.parametrize("synchronize", [True, False])
def test_compile(width, index_width, tiled, synchronize, monkeypatch):
    if not compile_only.ACTIVE:
        pytest.skip("requires AKR_COMPILE_ONLY=1")
    comm = DcpContextGather.__new__(DcpContextGather)
    comm.rank, comm.device = 0, torch.device("cuda", torch.cuda.current_device())
    comm._closed = False
    comm.nbytes = 4 * 1024 * 1024
    comm.peer = SimpleNamespace(host_addresses=tuple(range(0x1000, 0x9000, 0x1000)))
    comm.state = torch.zeros(2, device=comm.device, dtype=torch.int32)
    if not synchronize:
        comm.state = torch.empty(0, device=comm.device, dtype=torch.int32)
        kernel = compile_context_push(width, index_width, synchronize=False, tiled_fp4=tiled)
        monkeypatch.setattr("amd_kernels.attention.dcp8_context_gather_mla_idx.comm._push_kernel", lambda *args: kernel)
    comm.exchange_epoch = torch.zeros(1, device=comm.device, dtype=torch.int32)
    table = torch.zeros((1, 1), device=comm.device, dtype=torch.int32)
    comm.gather(mla_cache=torch.zeros((1, 128, width), device=comm.device, dtype=torch.uint8),
                index_cache=torch.zeros((1, 64, index_width + 4), device=comm.device, dtype=torch.uint8),
                mla_block_table=table, index_block_table=table, dst_block_table=table,
                seq_lens=torch.zeros(1, device=comm.device, dtype=torch.int32),
                query_start_loc=torch.zeros(2, device=comm.device, dtype=torch.int32),
                max_local_pages=1, dst_index_offset=2 * 1024 * 1024,
                index_row_bytes=index_width, tiled_fp4=tiled)
    comm.barrier()
