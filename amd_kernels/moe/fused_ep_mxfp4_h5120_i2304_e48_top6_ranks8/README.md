# Fused expert-parallel MoE, H5120 I2304 top6, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of DeepSeek-V4.1-Flash (384 experts over 8 ranks, `epr` = 48 local experts
by default; any `epr` <= 63 is a shape parameter, 48, 49, 56 and 63 are tested): MXFP8 quantize of bf16 rows (or MXFP8
rows as given), dispatch to the owner ranks (one row per distinct destination), route records, GEMM1 with
`silu(min(g, 10)) * clamp(u, -10, 10)` and MXFP8 requant in the epilogue, GEMM2 with route weights and a return of each
weighted row to the token's rank as its tile finishes, deterministic combine. Out: bf16 `[rows, 5120]`. Weights MXFP4
in AITER's shuffle layouts. No output atomics or fences, bitwise repeatable, graph capturable, counters reset by the
kernel. Per-rank row counts may differ (0 = idle rank .. 1024). `topk_ids` are physical rank-major ids (owner =
`id // epr`, -1 pads contribute zero), so an EPLB placement only renumbers ids. Contract: `reference.py` over all ranks
(cosine >= 0.99999). Assumptions: one `epr` for all ranks, one node (xGMI, IPC pools), one call in flight per device,
every rank calls every layer (idle ranks with 0 rows); a call returns only after every rank's GEMM2 finished.

Options (`ExpertParallel` keywords; the design is in the `kernel.py` module docstring):
- `shared_expert`: the layer's FP8 shared expert (e4m3, e8m0 per 32 x 32 block) in the same launch on MXFP8 rows,
  weight 1, its slot added last (`reference.ep_reference(shared_expert=...)`), up to `host.SHARED_TOKENS` tokens.
- `fp8_return` (experimental): a call where every rank runs the 128-row tier returns the routed rows as MXFP8 (e8m0
  per 32 columns; `reference.ep_reference(mxfp8_return=True)`). Validate the model's accuracy before use.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts (and its FP8 shared expert) in the kernel layouts.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, one per process); calling it runs a
  layer on the rank's bf16 or MXFP8 rows.
- `ExpertParallel.warm_up`: compiles every variant (a collective, before capture).
- `moe.prepare_expert_parallel` / `moe.expert_parallel`: the op entries; `host.DISPATCH` / `host.sized_tokens` pick the
  tile tier by token count.

## Performance

8 x MI355X, epr 49 with an EPLB placement, MXFP8 rows, rows hint = T, graph replay of 8 inputs, us per call (max over
ranks), mean of two same-session runs per arm in ABBA order. Cells: without / with `fp8_return`.

| T per rank | 576 | 672 | 768 |
|---|---|---|---|
| uniform, routed + shared expert | 282.5 / 268.7 | 305.5 / 286.8 | 329.0 / 305.0 |
| uniform, routed | 268.5 / 249.2 | 292.8 / 268.9 | 315.3 / 288.3 |
| zipf, routed + shared expert | 398.7 / 376.4 | 449.2 / 419.0 | 479.8 / 445.9 |
| zipf, routed | 391.7 / 366.8 | 439.6 / 404.5 | 468.7 / 430.4 |

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py --mxfp8 \
    --shared --hint 1 --epr 49 --tokens 576,672,768 --routes uniform,zipf --fp8-return  # the table's arms: +/- flag
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (`tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a plumbing check only).
