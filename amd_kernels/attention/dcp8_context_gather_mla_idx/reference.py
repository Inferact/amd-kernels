# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Byte-exact CPU reference for rank-interleaved context pages."""



def context_gather_reference(mla, index, mla_tables, index_tables, seq_lens,
                             query_start_loc, dst_table, output, index_offset,
                             index_row_bytes, tiled_fp4=False):
    """Populate a copy of output, retaining bytes outside the valid context."""
    result = output.clone()
    row_bytes = mla[0].shape[-1]
    index_page_bytes = 64 * (index_row_bytes + 4)
    for req, length in enumerate(seq_lens.tolist()):
        context = length - int(query_start_loc[req + 1] - query_start_loc[req])
        first = int(dst_table[req, 0])
        for token in range(length):
            rank, local = token % 8, token // 8
            page, row = divmod(local, 64)
            dest_page, dest_row = first + token // 64, token % 64
            if token < context:
                block_col, block_row = divmod(local, mla[rank].shape[1])
                block = int(mla_tables[rank][req, block_col])
                start = (dest_page * 64 + dest_row) * row_bytes
                result[start:start + row_bytes] = mla[rank][block, block_row]
            block = int(index_tables[rank][req, page])
            source = index[rank][block].flatten()
            target = index_offset + dest_page * index_page_bytes
            values = source[:64 * index_row_bytes]
            destination = result[target:target + 64 * index_row_bytes]
            if tiled_fp4:
                destination.view(-1, 64, 16)[:, dest_row, :] = values.view(-1, 64, 16)[:, row, :]
            else:
                destination.view(64, -1)[dest_row] = values.view(64, -1)[row]
            for group in range(4):
                src = group * 64 + (row % 16) * 4 + row // 16 if tiled_fp4 else row * 4 + group
                dst = group * 64 + (dest_row % 16) * 4 + dest_row // 16 if tiled_fp4 else dest_row * 4 + group
                result[target + 64 * index_row_bytes + dst] = source[64 * index_row_bytes + src]
        if tiled_fp4:
            # A partial packed scale word zero-fills its remaining quarters.
            for token in range(length, ((length + 63) // 64) * 64):
                if token % 8 >= min(8, length % 64 or 64):
                    continue
                target = index_offset + (first + token // 64) * index_page_bytes + 64 * index_row_bytes
                for group in range(4):
                    result[target + group * 64 + token % 16 * 4 + token % 64 // 16] = 0
    return result
