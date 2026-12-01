# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Preallocated torch pack, RCCL all-gather and scatter reference baseline.

The baseline packs only the per-request local row bound, not the maximum page
count for every request. It preserves both packed indexer layouts. Metadata maps
are built before timing; no allocation or CPU tensor inspection occurs in replay.
"""

import torch
import torch.distributed as dist

from .fused import remap


class StagedGather:
    def __init__(self, rank, args, lengths, queries, tables, dst, initial, group):
        self.group = group
        self.mla = args["mla_cache"]
        self.index = args["index_cache"]
        self.output = initial.clone()
        device = self.mla.device
        width = self.mla.shape[-1]
        iw = args["index_row_bytes"]
        tiled = args["tiled_fp4"]
        offset = args["dst_index_offset"]
        local_rows = [(int(n) + 7) // 8 for n in lengths]
        count = sum(local_rows)
        self.stride = (count * (width + iw + 4) + 15) // 16 * 16
        self.send = torch.zeros(self.stride, dtype=torch.uint8, device=device)
        self.recv = torch.empty(8 * self.stride, dtype=torch.uint8, device=device)
        self.pm = self.send[:count * width].view(count, width)
        self.pi = self.send[count * width:count * (width + iw)].view(-1, 16)
        self.ps = self.send[count * (width + iw):count * (width + iw + 4)]
        pack_m, pack_i, pack_s = [], [], []
        src_m, src_i, src_s, dst_m, dst_i, dst_s, zero_s = [], [], [], [], [], [], []
        start = 0
        page_bytes = 64 * (iw + 4)
        for req, length in enumerate(lengths.tolist()):
            for row in range(local_rows[req]):
                block_col, block_row = divmod(row, self.mla.shape[1])
                block = int(tables[rank][req, block_col])
                pack_m.append(block * self.mla.shape[1] + block_row)
                block = int(tables[rank][req, row // 64])
                for col in range(iw // 16):
                    pos = col * 64 + row % 64 if tiled else row % 64 * (iw // 16) + col
                    pack_i.append(block * page_bytes // 16 + pos)
                for g in range(4):
                    pos = g * 64 + row % 16 * 4 + row % 64 // 16 if tiled else row % 64 * 4 + g
                    pack_s.append(block * page_bytes + 64 * iw + pos)
            context = length - int(queries[req + 1] - queries[req])
            first = int(dst[req, 0])
            for token in range(length):
                owner, local = token % 8, start + token // 8
                page, row = first + token // 64, token % 64
                if token < context:
                    for col in range(width // 16):
                        src_m.append((owner * self.stride + local * width) // 16 + col)
                        dst_m.append((page * 64 + row) * (width // 16) + col)
                for col in range(iw // 16):
                    pos = col * 64 + row if tiled else row * (iw // 16) + col
                    src_i.append((owner * self.stride + count * width + local * iw) // 16 + col)
                    dst_i.append((offset + page * page_bytes) // 16 + pos)
                for g in range(4):
                    pos = g * 64 + row % 16 * 4 + row // 16 if tiled else row * 4 + g
                    src_s.append(owner * self.stride + count * (width + iw) + local * 4 + g)
                    dst_s.append(offset + page * page_bytes + 64 * iw + pos)
            if tiled:
                for token in range(length, ((length + 63) // 64) * 64):
                    if token % 8 < min(8, length % 64 or 64):
                        for g in range(4):
                            zero_s.append(offset + (first + token // 64) * page_bytes + 64 * iw
                                          + g * 64 + token % 16 * 4 + token % 64 // 16)
            start += local_rows[req]
        self.pack_maps = [torch.tensor(x, dtype=torch.int64, device=device) for x in (pack_m, pack_i, pack_s)]
        self.src_maps = [torch.tensor(x, dtype=torch.int64, device=device) for x in (src_m, src_i, src_s)]
        self.dst_maps = [torch.tensor(x, dtype=torch.int64, device=device) for x in (dst_m, dst_i, dst_s)]
        self.zero = torch.tensor(zero_s, dtype=torch.int64, device=device)
        self.scratch = [torch.empty((len(x), 16), dtype=torch.uint8, device=device) for x in (src_m, src_i)]
        self.scratch.append(torch.empty(len(src_s), dtype=torch.uint8, device=device))

    def pack(self):
        torch.index_select(self.mla.view(-1, self.mla.shape[-1]), 0, self.pack_maps[0], out=self.pm)
        torch.index_select(self.index.view(-1, 16), 0, self.pack_maps[1], out=self.pi)
        torch.index_select(self.index.view(-1), 0, self.pack_maps[2], out=self.ps)

    def exchange(self):
        dist.all_gather_into_tensor(self.recv, self.send, group=self.group)

    def scatter(self):
        for i in range(3):
            source = self.recv.view(-1, 16) if i < 2 else self.recv
            target = self.output.view(-1, 16) if i < 2 else self.output
            torch.index_select(source, 0, self.src_maps[i], out=self.scratch[i])
            target.index_copy_(0, self.dst_maps[i], self.scratch[i])
        if self.zero.numel():
            self.output.index_fill_(0, self.zero, 0)

    def __call__(self):
        self.pack()
        self.exchange()
        self.scatter()

    def prepare_fused(self):
        if max(self.recv.numel(), self.index.numel()) >= 2**31:
            raise ValueError("fused staging maps require source byte offsets below 2 GiB")
        device = self.mla.device
        width = self.mla.shape[-1] // 16
        pm = (self.pack_maps[0][:, None] * width + torch.arange(width, device=device)).flatten()
        sv = torch.cat((pm, self.pack_maps[1])).int()
        self.pack_split = pm.numel()
        self.fused_pack_maps = (sv, torch.arange(sv.numel(), dtype=torch.int32, device=device),
                                self.pack_maps[2].int(),
                                torch.arange(self.ps.numel() // 4, dtype=torch.int32, device=device)
                                + sv.numel() * 4)
        words = {}
        for src, dst in zip(self.src_maps[2].cpu().tolist(), self.dst_maps[2].cpu().tolist(), strict=True):
            words.setdefault(dst // 4, [-1] * 4)[dst % 4] = src
        for dst in self.zero.cpu().tolist():
            words.setdefault(dst // 4, [-1] * 4)[dst % 4] = -1
        self.fused_scatter_maps = (
            torch.cat(self.src_maps[:2]).int(), torch.cat(self.dst_maps[:2]).int(),
            torch.tensor(list(words.values()), dtype=torch.int32, device=device).flatten(),
            torch.tensor(list(words), dtype=torch.int32, device=device))

    def pack_fused(self):
        remap(self.mla, self.index, self.send, self.fused_pack_maps, self.pack_split,
              torch.cuda.current_stream())

    def scatter_fused(self):
        remap(self.recv, self.recv, self.output, self.fused_scatter_maps, 0,
              torch.cuda.current_stream())

    def fused(self):
        self.pack_fused()
        self.exchange()
        self.scatter_fused()
