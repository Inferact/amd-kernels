# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Graph replay of ``topk_rows`` over logits tiles larger than the LLC, with the stock per-row top-k calls of the same rows
(``top_k_per_row_prefill``, and ``top_k_per_row_decode`` on rows ``[0, ke)``) as the caller's reference; roofline table.

    python3 benchmarks/indexer/mxfp4_prefill_topk_d128_h32_top512/benchmark_topk.py [--cases 0,1,..] [json]
    python3 benchmarks/indexer/mxfp4_prefill_topk_d128_h32_top512/benchmark_topk.py --case 384,206000,causal [json]

The roofline is the logits window read once (4 bytes per key of every row's window) at the measured HBM read ceilings
(6.5 TB/s plain loads, 6.9 TB/s nontemporal) and against a read-only kernel streaming the same window
(`read_floor`: the ceiling of this access pattern, one workgroup per row, the same loads, no compare).
"""

import json
import statistics
import sys

import torch

from amd_kernels.indexer.mxfp4_prefill_topk_d128_h32_top512 import host
from tests.indexer.mxfp4_prefill_topk_d128_h32_top512.inputs import (
    make_logits,
    make_windows,
)

HBM_PLAIN_TBS = 6.5
HBM_NT_TBS = 6.9
LLC_BYTES = 256 * 2**20
# (rows, width, windows): DSv4.1-Flash prefill chunks over the ~72K compressed keys of a 139K-token context (5248 rows:
# one 5120-token chunk + 128 replay rows; 1859: the 512 MB logits split of it), a 1M-token context (262K keys), and a
# chunk of several requests
CASES = [
    (5248, 72_256, "causal"),
    (1859, 72_256, "causal"),
    (1024, 72_256, "causal"),
    (256, 72_256, "causal"),
    (1859, 262_144, "causal"),
    (2048, 72_256, "requests"),
]


def replay_us(fn, iters=10, rounds=15):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / iters)
    return min(times), statistics.median(times)


def read_floor_fn(logits, ks, ke):
    """One workgroup per row reading its window with 16-byte nontemporal loads, XOR-reducing so the loads are kept."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import rocdl
    from flydsl.expr.primitive import range_constexpr
    from flydsl.expr.typing import T

    from amd_kernels.common import buffer_ops
    from amd_kernels.common.tensor_shim import _run_compiled

    I, I64 = fx.Int32, fx.Int64
    nt, u = 512, 8

    @flyc.kernel(known_block_size=[nt, 1, 1])
    def kern(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_out: fx.Int64, i64_stride: fx.Int64):
        tx = fx.thread_idx.x
        row = I(fx.block_idx.x)
        ks = I(rocdl.readfirstlane(T.i32, I(buffer_ops.buffer_load(buffer_ops.create_buffer_resource_from_addr(arg_ks), row, vec_width=1, dtype=I))))
        ke = I(rocdl.readfirstlane(T.i32, I(buffer_ops.buffer_load(buffer_ops.create_buffer_resource_from_addr(arg_ke), row, vec_width=1, dtype=I))))
        rsrc = buffer_ops.create_buffer_resource_from_addr(arg_lg + I64(row) * i64_stride * 4, num_records_bytes=i64_stride * 4)
        base = ks & I(-64)
        nit = (ke - base + (nt * 4 * u - 1)) // (nt * 4 * u)
        acc = I(0)
        for i, st in range(0, nit, 1, init=[acc, I(0)]):
            x = I(st[0])
            for v in range_constexpr(u):
                w = fx.Vector(buffer_ops.buffer_load(rsrc, base + I(i) * (nt * 4 * u) + (v * nt + tx) * 4, vec_width=4, dtype=I, cache_modifier=2))
                x = x ^ w[0] ^ w[1] ^ w[2] ^ w[3]
            res = yield [x, I(0)]
        buffer_ops.buffer_store(res[0], buffer_ops.create_buffer_resource_from_addr(arg_out), row * nt + tx)

    @flyc.jit
    def launch(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_out: fx.Int64, i64_stride: fx.Int64, rows: fx.Int32, stream: fx.Stream):
        kern(arg_lg, arg_ks, arg_ke, arg_out, i64_stride).launch(grid=(I64(rows), 1, 1), block=(nt, 1, 1), stream=stream)

    rows = logits.shape[0]
    sink = torch.empty(rows * nt, dtype=torch.int32, device=logits.device)

    def run():
        _run_compiled(launch, logits.data_ptr(), ks.data_ptr(), ke.data_ptr(), sink.data_ptr(), logits.stride(0), rows, torch.cuda.current_stream())

    return run


def aiter_fn(logits, ks, ke, out, stable):
    from aiter.ops.topk import top_k_per_row_prefill

    rows = logits.shape[0]

    def run():
        top_k_per_row_prefill(
            logits=logits, rowStarts=ks, rowEnds=ke, indices=out, values=None, numRows=rows,
            stride0=logits.stride(0), stride1=1, k=512, stable=stable,
        )  # fmt: skip

    return run


def aiter_decode_fn(logits, ke, out):
    from aiter.ops.topk import top_k_per_row_decode

    rows = logits.shape[0]

    def run():
        top_k_per_row_decode(logits, 1, ke, out, rows, logits.stride(0), 1, k=512)

    return run


def main():
    args = sys.argv[1:]
    cases = list(CASES)
    picked = range(len(cases))
    if args[:1] == ["--cases"]:
        picked = [int(i) for i in args[1].split(",")]
        args = args[2:]
    if args[:1] == ["--case"]:  # one (rows, width, windows) case, e.g. a width sweep at 384 rows
        rows, width, kind = args[1].split(",")
        cases, picked = [(int(rows), int(width), kind)], [0]
        args = args[2:]
    results = []
    print("rows  width    windows   window_GB  aiter_us  aiter_stable_us  aiter_decode_us  ours_us  speedup  read_floor_us  TB/s  %6.5  %6.9  %floor")
    for rows, width, kind in (cases[i] for i in picked):
        logits = make_logits("gauss", rows, width)
        ks, ke = make_windows(rows, width, kind)
        window_bytes = float((ke - ks).clamp(min=0).sum()) * 4
        out = torch.empty(rows, 512, dtype=torch.int32, device="cuda")
        # cold inputs: several logits tiles when one is smaller than the LLC
        tiles = [logits] + [logits.clone() for _ in range(max(0, 2 * LLC_BYTES // logits.numel() // 4))]
        t_aiter = replay_us(lambda: [aiter_fn(t, ks, ke, out, False)() for t in tiles])[0] / len(tiles)
        t_stable = replay_us(lambda: [aiter_fn(t, ks, ke, out, True)() for t in tiles])[0] / len(tiles)
        causal = bool((ks == 0).all())
        t_decode = (replay_us(lambda: [aiter_decode_fn(t, ke, out)() for t in tiles])[0] / len(tiles)) if causal else float("nan")
        t_ours = replay_us(lambda: [host.topk_rows(t, ks, ke, out) for t in tiles])[0] / len(tiles)
        floors = [read_floor_fn(t, ks, ke) for t in tiles]
        t_floor = replay_us(lambda: [f() for f in floors])[0] / len(tiles)
        tbs = window_bytes / t_ours / 1e6
        print(
            f"{rows:5d} {width:7d} {kind:9s} {window_bytes / 1e9:9.2f} {t_aiter:9.0f} {t_stable:15.0f} {t_decode:15.0f} {t_ours:8.0f} {t_aiter / t_ours:7.2f}x "
            f"{t_floor:13.0f} {tbs:5.2f} {100 * tbs / HBM_PLAIN_TBS:5.0f}% {100 * tbs / HBM_NT_TBS:5.0f}% {100 * t_floor / t_ours:6.0f}%"
        )
        results.append(dict(rows=rows, width=width, windows=kind, aiter_us=t_aiter, aiter_stable_us=t_stable, aiter_decode_us=t_decode, us=t_ours, floor_us=t_floor, tbs=tbs))
        del tiles, logits
    if args:
        json.dump(results, open(args[0], "w"), indent=1)


if __name__ == "__main__":
    main()
