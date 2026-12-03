# Fused expert-parallel MoE, H5120 I2304 E16 top3, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of the DeepSeek-V4.1-Flash DSpark draft (128 experts over 8 ranks, `epr` =
16 local experts by default; any `epr` <= 63 is a shape parameter, 16 and 20 are tested; 3 experts per token): MXFP8
quantize of bf16 rows (or MXFP8 rows as given), dispatch to the owner ranks (one row per distinct destination), route
records, GEMM1 with `silu(min(g, 10)) * clamp(u, -10, 10)` and MXFP8 requant in the epilogue, GEMM2 with route weights and
a return of each weighted row to the token's rank as its tile finishes, deterministic combine of the three slots. Out:
bf16 `[rows, 5120]`. The shape variant of
[`moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8`](../fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/README.md) (the target
layers): the same kernel with this shape's constants and dispatch tiers. Weights MXFP4 in AITER's shuffle layouts. No
output atomics or fences, bitwise repeatable, graph capturable, counters reset by the kernel. Per-rank row counts may
differ (0 = idle rank .. 1024). `topk_ids` are physical rank-major ids (owner = `id // epr`, -1 pads contribute zero).
Contract: `reference.py` over all ranks (cosine >= 0.99999). Assumptions: one `epr` for all ranks, one node (xGMI, IPC
pools), one call in flight per device, every rank calls every layer (idle ranks with 0 rows); a call returns only after
every rank's GEMM2 finished.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts in the kernel layouts, once, before graph capture.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every draft layer); calling it runs the layer on the rank's bf16 or MXFP8 rows.
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

Callers reach it through `amd_kernels.moe.expert_parallel` with key (8, 5120, 2304, 3). `host.DISPATCH` /
`host.sized_tokens` pick the tile tier by token count (5 draft rows per request: 5-640 rows per rank in serving).

## Performance

8 x MI355X, graph replay of 100 distinct bf16 inputs, us per call (max over ranks), median of 2 A B B A samples (spread
under 1 %); zipf = Zipf 1.2 expert popularity, hot = every route on rank 0.

| T per rank | 1 | 5 | 40 | 80 | 160 | 320 | 640 | 1024 |
|---|---|---|---|---|---|---|---|---|
| uniform | 40.3 | 57.8 | 76.4 | 85.4 | 96.6 | 118.2 | 191.3 | 292.3 |
| zipf | 39.4 | 52.9 | 82.6 | 100.8 | 135.7 | 202.4 | 361.2 | 550.2 |
| hot | 56.2 | 65.5 | 123.8 | 148.9 | 249.7 | 446.4 | 826.4 | 1261.1 |

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/benchmark_experts.py
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a
plumbing check only).
