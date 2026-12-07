# Fused expert-parallel MoE, H5120 I2304 top6, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of DeepSeek-V4.1-Flash (384 experts over 8 ranks, `epr` = 48 local experts
by default; any `epr` <= 63 is a shape parameter, 48, 49, 56 and 63 are tested): MXFP8 quantize of bf16 rows (or MXFP8
rows as given), dispatch to the owner ranks (one row per distinct destination), route records, GEMM1 with
`silu(min(g, 10)) * clamp(u, -10, 10)` and MXFP8 requant in the epilogue, GEMM2 with route weights and a return of each
weighted row to the token's rank as its tile finishes, deterministic combine. Out: bf16 `[rows, 5120]`. Weights MXFP4 in
AITER's shuffle layouts. No output atomics or fences, bitwise repeatable, graph capturable, counters reset by the kernel.
Per-rank row counts may differ (0 = idle rank .. 1024). `topk_ids` are physical rank-major ids (owner = `id // epr`,
-1 pads contribute zero), so an EPLB placement only renumbers ids. Contract: `reference.py` over all ranks (cosine >=
0.99999). Assumptions: one `epr` for all ranks, one node (xGMI, IPC pools), one call in flight per device, every rank
calls every layer (idle ranks with 0 rows); a call returns only after every rank's GEMM2 finished. Option: the layer's
FP8 shared expert (checkpoint e4m3, e8m0 per 32 x 32 block) in the same launch on MXFP8 rows, weight 1, its slot added
last (`reference.ep_reference(shared=...)`), up to 448 sized tokens (`host.SHARED_TOKENS`); above, the caller's own.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts (`shared`: + the FP8 shared expert) in the kernel layouts.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer); calling it runs the layer on the rank's bf16 or MXFP8 rows (`shared=True`: + shared;
  `shares` says per call whether it runs, else call with `w.routed()`).
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

`host.DISPATCH` / `host.sized_tokens` pick the tile tier by token count: tiles are sized for twice the rank's tokens
(a rank owning hot experts receives more), 32-row blocks from 9 tokens, 8-wave 64-row blocks from 49.

## Performance

8 x MI355X, bf16 rows, graph replay of 32 distinct calls over 4 weight sets (3.6 GB per rank, read cold), us per
call (max over ranks), median of 18 rounds from two same-process A/B batches with the arm order swapped; zipf = Zipf
1.2 expert popularity, hot = every route on rank 0. Cells: the baseline (this package's kernel on amd-kernels
main ce97074) / this kernel; outputs bit-identical.

| T per rank | 1 | 16 | 32 | 64 | 128 | 192 | 384 | 512 | 768 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 47.2 / 47.2 | 146.0 / 144.1 | 158.9 / 157.0 | 170.8 / 170.1 | 182.0 / 180.0 | 191.7 / 189.6 | 235.1 / 227.1 | 307.9 / 275.2 | 352.9 / 326.0 |
| zipf | 41.4 / 40.4 | 108.2 / 106.9 | 138.7 / 137.1 | 174.0 / 163.2 | 234.6 / 215.2 | 287.9 / 249.8 | 443.5 / 368.1 | 547.2 / 450.7 | 761.5 / 622.5 |
| hot | 112.2 / 112.5 | 156.6 / 155.3 | 207.4 / 205.2 | 239.2 / 219.1 | 413.6 / 361.7 | 583.2 / 495.5 | 1050.4 / 913.3 | 1350.1 / 1205.5 | 1775.0 / 1676.8 |

Limit (uniform, phases from `AKR_EP_TRACE=1`): to T 192 the HBM weight stream binds, 87-94 % of the measured
7.15 TB/s inside the GEMM loops but 71-77 % for the whole call (arrival, tail and the first tile leave HBM idle); from
T 384 the return stores bind (T 768: 47 MB in 122 us = the 360 GB/s xGMI ceiling; whole call 48-63 % of HBM).
Overlapping dispatch / return with the weight stream (expert-group dispatch, GEMM2 mixed into GEMM1) did not pay off.

FP8 shared expert (8 cold weight sets, M = tokens per rank) over the routed experts alone: uniform M16-448 +3.8 to
+9.0 us (2.1-5.2 %; M96 +8.2, M192 +6.9), skewed M32-448 +2.1 to +17.6 us (1.6-5.2 %), skewed M16 +13 to +16 us.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a
plumbing check only); the tests take 30 s warm. `benchmark_timeline.py` prints the per-rank phase timeline.
