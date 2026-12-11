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
last (`reference.ep_reference(shared_expert=...)`), up to 512 tokens and rows hint (`host.SHARED_TOKENS`; above, the
caller's own); a pool with it takes MXFP8 rows only and at most 62 (`NE_MAX - 1`) local experts.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts in the kernel layouts (`shared_expert`: + the FP8 shared
  expert, in new tensors: the load holds a transient copy of the local experts).
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer); calling it runs the layer on the rank's bf16 or MXFP8 rows (`shared_expert=True`: + shared;
  `shares` says per call whether it runs, else call with `w.routed()`).
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

`host.DISPATCH` / `host.sized_tokens` pick the tile tier by token count: tiles are sized for twice the rank's tokens
(a rank owning hot experts receives more), 32-row blocks from 9 tokens, 8-wave 64-row blocks from 49.

## Performance

8 x MI355X, MXFP8 rows, graph replay of 32 distinct calls over 4 weight sets (3.6 GB per rank, read cold), us per
call (max over ranks), median of 18 rounds from two same-process A/B batches with the arm order reversed; zipf = Zipf
1.2 expert popularity, hot = every route on rank 0. Cells: the baseline (this package's kernel on amd-kernels main
before these changes) / this kernel / this kernel with the FP8 shared expert in the launch (up to 448 tokens);
the first two bit-identical.

| T per rank | 1 | 16 | 32 | 64 | 128 | 192 | 384 | 512 | 768 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 48.7 / 48.6 / 48.2 | 146.3 / 144.3 / 150.5 | 158.0 / 156.0 / 164.1 | 169.8 / 168.6 / 175.6 | 180.5 / 177.4 / 185.9 | 190.8 / 187.4 / 195.1 | 232.2 / 224.0 / 230.8 | 332.5 / 265.7 / - | 390.9 / 327.7 / - |
| zipf | 43.1 / 41.7 / 41.7 | 108.6 / 106.5 / 116.5 | 136.7 / 135.2 / 141.1 | 171.8 / 161.1 / 169.8 | 229.8 / 211.5 / 222.2 | 283.5 / 248.3 / 261.4 | 434.0 / 368.4 / 380.6 | 618.5 / 459.9 / - | 820.8 / 625.6 / - |
| hot | 111.3 / 112.0 / 111.6 | 155.6 / 153.4 / 162.7 | 206.4 / 204.0 / 210.4 | 238.1 / 217.1 / 225.9 | 411.1 / 359.8 / 369.4 | 579.8 / 494.0 / 508.7 | 1048.3 / 911.3 / 921.4 | 1348.1 / 1129.6 / - | 1986.5 / 1678.0 / - |

Limit (uniform, phases from `AKR_EP_TRACE=1`): to T 192 the HBM weight stream binds, 87-94 % of the measured
7.15 TB/s inside the GEMM loops but 71-77 % for the whole call (arrival, tail and the first tile leave HBM idle); from
T 384 the return stores bind (T 768: 47 MB in 122 us = the 360 GB/s xGMI ceiling; whole call 48-63 % of HBM).
Overlapping dispatch / return with the weight stream (expert-group dispatch, GEMM2 mixed into GEMM1) did not pay off.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a
plumbing check only); the tests take 38 s warm. `benchmark_timeline.py` prints the per-rank phase timeline.
