# Fused expert-parallel MoE, H5120 I2304 E16 top3, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of the DeepSeek-V4.1-Flash DSpark draft (128 experts over 8 ranks, `epr` =
16 local experts by default; any `epr` <= 63 is a shape parameter (<= 62 with the shared expert), 16, 18 and 20 are
tested; 3 experts per token): MXFP8 quantize of bf16 rows (or MXFP8 rows as given), dispatch to the owner ranks (one row
per distinct destination), route records, GEMM1 with `silu(min(g, 10)) * clamp(u, -10, 10)` and MXFP8 requant in the
epilogue, GEMM2 with route weights and a return of each weighted row to the token's rank as its tile finishes,
deterministic combine of the three slots. Optionally the layer's FP8 shared expert in the same launch
(`ExpertParallel(shared_expert=True)`, MXFP8 rows; its slot is added after the routed ones). Out: bf16 `[rows, 5120]`.
The shape variant of [`moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8`](../fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/README.md)
(the target layers): the same kernel source at this shape's constants (`E`, `TOPK` in `kernel.py` / `reference.py`) with this
shape's dispatch tiers (`host.DISPATCH`: the 64-row tier up to 640 tokens). Its outputs are bitwise equal to the
previous e16 kernel's in every tier (uniform, skewed, all-to-rank-0 routing, idle ranks, 16 and 18 experts per rank).
Weights MXFP4 in AITER's shuffle layouts. No output atomics or fences, bitwise repeatable, graph capturable, counters
reset by the kernel. Per-rank row counts may differ (0 = idle rank .. 1024). `topk_ids` are physical rank-major ids
(owner = `id // epr`, -1 pads contribute zero). Contract: `reference.py` over all ranks (cosine >= 0.99999).
Assumptions: one `epr` for all ranks, one node (xGMI, IPC pools), one call in flight per device, every rank calls every
layer (idle ranks with 0 rows); a call returns only after every rank's GEMM2 finished.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts in the kernel layouts, once, before graph capture.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every draft layer); calling it runs the layer on the rank's bf16 or MXFP8 rows. `shared_expert=True`:
  calls may also run the layer's shared expert (weights from `ExpertWeights.from_row_major(..., shared_expert=...)`)
  where `ExpertParallel.runs_shared_expert` holds; other calls pass `w.routed()`.
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

Callers reach it through `amd_kernels.moe.expert_parallel` with key (8, 5120, 2304, 3). `host.DISPATCH` /
`host.sized_tokens` pick the tile tier by token count (5 draft rows per request: 5-640 rows per rank in serving).

## Performance

8 x MI355X, graph replay of 100 distinct bf16 inputs, us per call (max over ranks), mean of the A B B A rounds (spread
under 1 %); zipf = Zipf 1.2 expert popularity, hot = every route on rank 0. In parentheses: the previous e16 kernel
(its own source, before this package took the e48 package's), same session.

| T per rank | 1 | 5 | 40 | 80 | 160 | 320 | 640 | 1024 |
|---|---|---|---|---|---|---|---|---|
| uniform | 36.6 (39.3) | 57.4 (55.6) | 74.2 (75.3) | 81.4 (84.6) | 92.8 (96.2) | 107.5 (116.7) | 156.1 (186.2) | 236.4 (274.5) |
| zipf | 34.4 (38.3) | 51.0 (49.4) | 79.9 (81.4) | 86.5 (98.7) | 115.3 (129.4) | 169.5 (196.9) | 292.6 (350.2) | 434.6 (521.9) |
| hot | 56.2 (56.5) | 63.6 (65.4) | 119.3 (121.8) | 119.1 (145.7) | 200.6 (243.7) | 377.3 (437.2) | 723.7 (813.0) | 1118.5 (1187.5) |

With the DeepSeek-V4.1-Flash draft's decode expert popularity (AgentX) through an EPLB placement (3 draft layers in
turn, MXFP8 rows, us per call): 0 redundant experts (`epr` 16) 160.9 / 170.6 / 183.4 / 193.9 at 510 / 555 / 600 / 640
tokens (previous kernel 190.0 / 206.3 / 221.7 / 235.6); 16 redundant experts (`epr` 18) 141.5 / 142.1 / 148.6 / 155.3
(165.4 / 169.3 / 177.0 / 182.7). The FP8 shared expert in the launch adds 21-27 us per call against ~47 us for separate
shared-expert GEMMs.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/benchmark_experts.py
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8/benchmark_timeline.py --world 8
```
Needs 8 GPUs (`tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a plumbing check only).
