# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Sweep of the decode launch's (K slices, row splits) per row count (``decode.CONFIG``); with ``--quant``, the configured
split with the quant on tile 3 vs shared by the column tiles (``decode.SHARED_QUANT_FROM``): graph replay, 80 cold gates.
Run: python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h8192/sweep_decode.py [--quant] [M ...]"""
import os, sys, struct, torch
sys.path.insert(0, os.path.dirname(__file__))
from benchmark_router import timing
from amd_kernels.common.tensor_shim import _run_compiled
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192 import decode as D
from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192.reference import shuffle_weight, max_blocks
dev = "cuda"; torch.manual_seed(0)
bits = struct.unpack("<i", struct.pack("<f", 2.828))[0]
bias = (torch.randn(256, device=dev) * 0.05).float()
ws = [shuffle_weight((torch.randn(256, 8192, device=dev) * 0.02).to(torch.bfloat16)) for _ in range(80)]
splits = [(8, 1), (16, 1), (32, 1), (8, 2), (16, 2), (32, 2), (8, 4), (16, 4), (8, 8), (16, 8)]
LDS_X_MAX = 144 * 1024  # of the 160 KiB LDS: the x tile's bytes, the rest (sort table, bias) stays under 16 KiB
quant = "--quant" in sys.argv
for m in [int(v) for v in sys.argv[1:] if v != "--quant"] or [7, 28, 56, 72, 112, 144, 224, 288, 304, 336, 384, 448]:
    mt = (m + 15) // 16; bm = 16 if m <= 256 else 32; rows = max_blocks(m, bm) * bm
    x = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
    xq = torch.empty(m, 8192, dtype=torch.uint8, device=dev); xs = torch.empty(m, 256, dtype=torch.uint8, device=dev)
    tw = torch.empty(m, 8, device=dev); ti = torch.empty(m, 8, dtype=torch.int32, device=dev)
    sid = torch.empty(rows, dtype=torch.int32, device=dev); swt = torch.empty(rows, device=dev)
    eid = torch.empty(rows // bm, dtype=torch.int32, device=dev); nv = torch.zeros(1, dtype=torch.int32, device=dev)
    out = f"M={m:4d}"
    for sp, sq in [(D.CONFIG[mt], q) for q in (False, True)] if quant else [(sp, None) for sp in splits]:
        ks, ms = sp
        mtp = -(-mt // ms)
        if 4 * ks * ms > 256 or mtp * 16 * 2 * (128 // ks) * 64 > LDS_X_MAX or (D.grid(mt, sp) // 4) * 3 * 4 < 16 * mt:
            continue
        part = torch.zeros(D.partial_bytes(mt, sp), dtype=torch.uint8, device=dev); flags = torch.zeros(D.FLAG_WORDS, dtype=torch.int32, device=dev)
        exe = D.compile_route_decode(mt, bm, 0, sp, share_quant=sq)
        f = lambda w: _run_compiled(exe, x.data_ptr(), w.data_ptr(), bias.data_ptr(), part.data_ptr(), flags.data_ptr(), xq.data_ptr(), xs.data_ptr(),
                                    tw.data_ptr(), ti.data_ptr(), sid.data_ptr(), swt.data_ptr(), eid.data_ptr(), nv.data_ptr(), m, 64, bits, rows, torch.cuda.current_stream())
        f(ws[0]); torch.cuda.synchronize()
        out += f" {ks}x{ms}{'' if sq is None else '/shared' if sq else '/tile3'}={timing([lambda w=w: f(w) for w in ws]):6.2f}"
    print(out, flush=True)
