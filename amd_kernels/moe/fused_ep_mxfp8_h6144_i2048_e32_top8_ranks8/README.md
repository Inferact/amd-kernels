# Fused expert-parallel MoE, MXFP8, H6144 I2048 top8, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of GLM-5.4 (256 experts over 8 ranks, `epr` = 32 local experts by default;
any `epr` <= 63 is a shape parameter, 32, 33 and 63 are tested): MXFP8 quantize of bf16 rows (or MXFP8 rows as given),
dispatch to the owner ranks (one row per distinct destination), route records, GEMM1 with `silu(g) * u` (no clamp) and
MXFP8 requant in the epilogue, GEMM2 with route weights and a return of each weighted row to the token's rank as its
tile finishes, deterministic combine. Out: bf16 `[rows, 6144]`. Weights MXFP8 (e4m3, 1x32 e8m0 scales along K) in the
layouts of `reference.py` (`w13_layout`, `w2_layout`, `w13_scale_layout`, `w2_scale_layout`). No output atomics or
fences, bitwise repeatable, graph capturable, counters reset by the kernel. Per-rank row counts may differ (0 = idle
rank .. 1024). `topk_ids` are physical rank-major ids (owner = `id // epr`, -1 pads contribute zero). Contract:
`reference.py` over all ranks (bounds in the tests). Assumptions: one `epr` for all ranks, one node (xGMI, IPC pools),
one call in flight per device, 256 compute units (8 XCDs), every rank calls every layer (idle ranks with 0 rows); a call
returns only after every rank's GEMM2 finished. Option: an MXFP8 shared expert (same layouts, one slot) in the same
launch on MXFP8 rows, weight 1, its slot added last (`reference.ep_reference(shared_expert=...)`); a pool with it takes
MXFP8 rows only and at most 62 (`NE_MAX - 1`) local experts.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts (row-major e4m3 `[epr, 2I, H]` / `[epr, H, I]` and e8m0
  scales `[epr, 2I, H/32]` / `[epr, H, I/32]`, gate rows before up rows) in the kernel layouts (`shared_expert`: + the
  MXFP8 shared expert). AITER's MXFP8 preshuffled tensors are these layouts already:
  `mxfp8_fused_ep_expert_weights(shuffled=True)` uses them without a copy.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer); calling it runs the layer on the rank's bf16 or MXFP8 rows.
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

`host.sized_tokens` picks the tile tier: 16-row blocks, 32-row from 9 own rows, 8-wave 64-row from 49 (4-wave tiers
290-322 VGPRs, 8-wave 239-246, no VGPR spills, 22-133 SGPR spills), one persistent workgroup per CU. Ranks with uneven
counts pass the same `rows_hint` (the largest count): a rank receives about the mean, not its own count.

## Performance

8 x MI355X, FlyDSL 0.5.5, bf16 rows, CUDA-graph replay of 8-16 distinct calls, us per call (slowest rank), median of ABBA
rounds. c16 spread: 19:0:3:7:0:4:8:17 scaled to a mean of T (GLM-5.4 DEP8, idle ranks included), uniform routing.

| T per rank | 4 | 8 | 16 | 24 | 32 | 64 | 96 |
|---|---|---|---|---|---|---|---|
| uniform | 157.0 | 187.1 | 200.9 | 203.1 | 204.6 | 222.1 | 227.8 |
| c16 spread | 155.4 | 191.3 | 203.7 | 219.2 | 218.9 | 297.2 | 395.0 |
| c16 spread, `rows_hint` = max count | 155.5 | 191.4 | 203.7 | 218.8 | 218.7 | 235.0 | 257.9 |

| rows on every rank | 128 | 160 | 161 | 256 | 384 | 512 |
|---|---|---|---|---|---|---|
| uniform | 238.8 | 244.0 | 244.9 | 319.0 | 356.0 | 464.3 |
| zipf 1.2 | 307.1 | 351.4 | 352.7 | 447.7 | 593.3 | 743.9 |
| hot (every route on one rank) | 650.3 | 780.2 | 782.9 | 1153.4 | 1646.0 | 2136.9 |

The entry serves up to `host.MAX_ROWS` = 512 rows per rank. Up to there the call beats the staged path (all-gather, local
experts, reduce-scatter) by 11-49% with uniform and zipf routing; `hot` above 160 rows takes 13-15% longer than it.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8/benchmark_experts.py --mxfp8
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8/benchmark_experts.py --imb c16 \
    --imb-tokens 4,8,16,24,32,64,96 --hint-max
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a
plumbing check only).
