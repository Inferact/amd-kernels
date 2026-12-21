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
last (`reference.ep_reference(shared_expert=...)`), in every tier up to `host.SHARED_TOKENS` (1024) tokens and rows
hint (in the 128-row tier in 64-row blocks whose GEMM1 tiles all run before the arrival wait); a pool with it takes
MXFP8 rows only and at most 62 (`NE_MAX - 1`) local experts. Option `fp8_return` (experimental): a call where every
rank runs the 128-row tier returns the routed rows as MXFP8 (e8m0 per 32 columns, 5280 instead of 10240 bytes per
row; `reference.ep_reference(mxfp8_return=True)`), else bf16; on DeepSeek-V4.1-Flash weights 2.2-2.5 % relative
RMS error of the layer output, the size of the MXFP8 input's own error: validate the model's accuracy before use.
Option `fp4_dispatch` (experimental): a call whose rows hint is above `host.FP4_DISPATCH_HINT` (512, so every rank runs
the 128-row tier; the ranks must pass the same hint) sends the routed rows as MXFP4 (e8m0 of `ceil_pow2(amax / 6)` per
32 columns, as AITER's MegaMoE a4w4 dispatch; 2720 instead of 5280 bytes per row) and runs GEMM1 as FP4 x FP4; GEMM2's
input and the shared expert's rows stay MXFP8 (`reference.ep_reference(mxfp4_dispatch=True)`): validate the model's
accuracy before use.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts in the kernel layouts (`shared_expert`: + the FP8 shared
  expert, in new tensors: the load holds a transient copy of the local experts).
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer); calling it runs the layer on the rank's bf16 or MXFP8 rows (`shared_expert=True`: + shared;
  `runs_shared_expert` says per call whether it runs, else call with `w.routed()`; `fp8_return=True`, also through
  `moe.prepare_expert_parallel`: MXFP8 returns in the 128-row tier; `fp4_dispatch=True`: MXFP4 rows above the hint
  bound).
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

`host.DISPATCH` / `host.sized_tokens` pick the tile tier by token count: tiles are sized for twice the rank's tokens
(a rank owning hot experts receives more), 32-row blocks from 9 tokens, 8-wave 64-row blocks from 49.

## Performance

8 x MI355X, MXFP8 rows, graph replay of 32 distinct calls over 4 weight sets (3.6 GB per rank, read cold), us per
call (max over ranks), median of 18 rounds from two same-process A/B batches with the arm order reversed; zipf = Zipf
1.2 expert popularity, hot = every route on rank 0. Cells: the baseline (this package's kernel on amd-kernels main
ce97074) / this kernel / this kernel with the FP8 shared expert in the launch (up to 512 tokens); the first two
bit-identical.

| T per rank | 1 | 16 | 32 | 64 | 128 | 192 | 384 | 480 | 512 | 768 |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 49.3 / 48.9 / 48.5 | 147.4 / 145.8 / 152.2 | 159.2 / 158.2 / 166.4 | 170.6 / 170.1 / 178.5 | 181.6 / 179.3 / 188.0 | 191.9 / 189.5 / 197.2 | 234.3 / 226.7 / 232.4 | 276.9 / 250.9 / 273.4 | 306.2 / 274.5 / 301.6 | 356.6 / 325.9 / - |
| zipf | 43.3 / 42.0 / 42.2 | 109.3 / 107.8 / 118.0 | 139.3 / 137.9 / 143.5 | 174.0 / 163.4 / 173.0 | 233.0 / 213.2 / 224.3 | 287.7 / 248.3 / 261.7 | 442.7 / 367.7 / 381.6 | 521.8 / 429.3 / 446.5 | 547.5 / 450.5 / 469.4 | 764.2 / 622.7 / - |
| hot | 112.5 / 112.2 / 110.7 | 155.9 / 154.6 / 160.9 | 207.1 / 204.0 / 209.0 | 238.5 / 217.4 / 223.8 | 411.0 / 360.3 / 366.7 | 579.8 / 493.9 / 506.2 | 1049.1 / 911.4 / 920.2 | 1265.7 / 1148.5 / 1156.6 | 1347.6 / 1203.8 / 1215.9 | 1766.4 / 1671.8 / - |

The shared expert in the 128-row tier (above 512 tokens; `benchmark_experts.py --shared --ninputs 32`, epr 48, T
tokens on every rank): the routed experts alone on a shared-expert pool / with the shared expert in the launch, us per
call (max over ranks), best of 2 rounds. For comparison, the shared expert as a separate MXFP8 chain (AITER gate_up
and down GEMMs, SiLU-mul + quant, bf16 add) took 63-65 us at 576-768 tokens and 114 us at 1024 on the same GPUs.

| T per rank | 512 (64-row tier) | 576 | 768 | 1024 |
|---|---|---|---|---|
| uniform | 267.2 / 292.8 | 268.7 / 283.1 | 313.7 / 324.5 | 406.0 / 429.3 |
| zipf | 427.9 / 461.9 | 475.0 / 486.2 | 591.1 / 609.4 | 756.2 / 773.9 |
| hot | 1168.5 / 1180.2 | 1202.2 / 1246.8 | 1594.5 / 1653.2 | 2098.0 / 2126.1 |

In the 128-row tier the shared GEMM1 tiles fit in the dispatch and arrival window (T 768: every rank's rows arrive at
56 us with and without them); the GEMM2 tiles add the cost, at the tail of the queue.

`fp8_return` in the 128-row tier (8 x MI355X, epr 49 with an EPLB placement, MXFP8 rows, rows hint = T, graph replay
of 8 inputs, us per call (max over ranks), the mean of two same-session runs of each arm in ABBA order): without /
with `fp8_return`.

| T per rank | 576 | 672 | 768 |
|---|---|---|---|
| uniform, routed + shared expert | 282.5 / 268.7 | 305.5 / 286.8 | 329.0 / 305.0 |
| uniform, routed | 268.5 / 249.2 | 292.8 / 268.9 | 315.3 / 288.3 |
| zipf, routed + shared expert | 398.7 / 376.4 | 449.2 / 419.0 | 479.8 / 445.9 |
| zipf, routed | 391.7 / 366.8 | 439.6 / 404.5 | 468.7 / 430.4 |

`fp4_dispatch` in the 128-row tier (8 x MI355X, epr 49 with an EPLB placement, routed + shared expert in the launch,
MXFP8 rows, rows hint = T, graph replay over 40 weight sets, us per call (event time), the mean of two same-session
runs of each arm in ABBA order; popularity = DeepSeek-V4.1-Flash decode expert counts through the placement): without
/ with `fp4_dispatch`. In `vllm bench forward` (DEP8, DeepSeek-V4.1-Flash, 612-720 tokens per rank) the fused MoE takes
0.8-1.0 ms less per step (40 layers).

| T per rank | 612 | 666 | 720 |
|---|---|---|---|
| popularity | 312.2 / 292.6 | 327.4 / 306.5 | 341.7 / 320.8 |
| uniform | 289.0 / 272.3 | 301.5 / 284.8 | 308.1 / 292.8 |

Limit (uniform, phases from `AKR_EP_TRACE=1`): to T 192 the HBM weight stream binds, 87-94 % of the measured
7.15 TB/s inside the GEMM loops but 71-77 % for the whole call (arrival, tail and the first tile leave HBM idle); from
T 384 the return grows (T 576-768: a launch without the return stores is 35-52 us faster, without the xGMI hop
22-38 us; most of the return overlaps the GEMM2 weight stream).
Overlapping dispatch / return with the weight stream (expert-group dispatch, GEMM2 mixed into GEMM1) did not pay off.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a
plumbing check only); the tests take 38 s warm. `benchmark_timeline.py` prints the per-rank phase timeline.
