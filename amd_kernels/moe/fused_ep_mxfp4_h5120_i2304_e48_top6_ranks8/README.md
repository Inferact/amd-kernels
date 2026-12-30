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
- `fp8_return` (experimental): a call where every rank runs the 128-row tier, or a 64-row call sized for
  `host.FP8_RETURN_FROM` (511) tokens or more, returns the routed rows as MXFP8 (e8m0 per 32 columns;
  `reference.ep_reference(mxfp8_return=True)`). Validate the model's accuracy before use.
- `fp4_dispatch` (experimental): a call whose rows hint is above `host.FP4_DISPATCH_HINT` (160) sends the routed rows
  as MXFP4 (e8m0 of `ceil_pow2(amax / 6)` per 32 columns, e2m1 nearest even) and runs GEMM1 as FP4 x FP4
  (`reference.ep_reference(mxfp4_dispatch=True)`). Every rank must pass the same rows hint (a call whose ranks
  disagree traps). Validate the model's accuracy before use.
- `fp4_gemm2` (experimental, with `fp4_dispatch`): those calls also write the routed experts' activations (GEMM1's
  output) as MXFP4 and run their GEMM2 as FP4 x FP4 (`reference.ep_reference(mxfp4_gemm2=True)`); the shared expert
  keeps MXFP8. Rank-local. Validate the model's accuracy before use.
- `shared_split` (with `shared_expert`, 128-row tier, rank-local): the shared GEMM2 tiles over the 8 XCD queues.
- `reg_epilogue` (with `fp8_return`, in the calls with MXFP4 rows): the MXFP8 return is quantized from the GEMM2
  accumulators and stored as whole rows. `record_decode` (the same calls, 64- and 128-row tiers): a work item's expert
  comes from one LDS record. Both rank-local, bitwise equal to the default.
- `early_claims` (64-row tier, rank-local): every record slot claimed at once; faster under uniform, slower under zipf.
- `mixed_blocks` (with `fp4_dispatch`, 64-row tier from `host.MIX_FROM`): experts above 64 rows in 128-row blocks.

## Entry points

- `ExpertWeights.from_row_major`: one layer's local experts (and its FP8 shared expert) in the kernel layouts.
- `ExpertParallel`: one rank's pool, control words and scratch; a call runs a layer, `warm_up` compiles (collectives).
- `moe.prepare_expert_parallel` / `moe.expert_parallel`: the op entries; `host.DISPATCH` picks the tile tier by tokens.

## Performance

8 x MI355X, epr 49 (EPLB placement), shared expert, MXFP8 return, MXFP4 rows, `fp4_gemm2`, hint = T, us per call (max
over ranks), popularity routing. Cells: without / with `reg_epilogue` + `record_decode` (72-240: `record_decode` only).

| T per rank | 72 | 240 | 420 | 612 | 720 | 1024 |
|---|---|---|---|---|---|---|
| popularity | 148.0 / 147.8 | 188.8 / 187.7 | 221.9 / 219.6 | 255.4 / 253.4 | 277.4 / 276.4 | 335.2 / 336.1 |

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_experts.py \
    --mxfp8 --shared --hint 1 --epr 49 --tokens 72,240,420,612,720,1024 --fp4-dispatch --fp8-return --fp4-gemm2 \
    --reg-epilogue --record-decode --early-claims
AKR_EP_TRACE=1 python3 benchmarks/moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8/benchmark_timeline.py --world 8
```

Needs 8 GPUs (`tests/multi_gpu8.py`; skipped with fewer, `AKR_OVERSUBSCRIBE=1` runs a plumbing check only).
