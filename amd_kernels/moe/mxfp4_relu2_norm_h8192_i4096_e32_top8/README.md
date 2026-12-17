# MXFP8 x MXFP4 ReLU² routed experts with per-expert output RMSNorm, H8192 I4096 top8 (gfx950)

## What it does

The routed experts of a 256-expert top-8 MoE with gate-only ReLU² experts, each expert's output RMS-normalized with its
own scale before the weighted top-k sum (Amazon Ergo); hidden 8192, intermediate 4096, FlyDSL only. Weights MXFP4 (e2m1
+ e8m0 per 32 K) in AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` layouts (`gate_up=False`); activations MXFP8
(e4m3 + e8m0 per 32) or bf16 (quantized in the routing launch). Per route: GEMM1 on the scaled FP4 x FP8 MFMA (fp32),
`relu(g)^2` in fp32, requantized to MXFP8 in the GEMM1 epilogue, GEMM2, one bf16 rounding. The combine normalizes each
slot over its row (`bf16(y * rsqrt(mean(y^2) + eps) * scale)`), weights it and sums a token's 8 slots in slot order
(fp32). No output atomics: runs are bitwise repeatable, graph replay equals eager. Contract: `reference.py`.
- Expert-parallel rank: 32 local experts (up to 64), local `topk_ids` (outside [0, E) contributes zero), FP32
  `topk_weights` and `norm_scale [E, 8192]`, out bf16 `[n, 8192]` or the unnormalized slots; with `ring_tables`
  (`reference.ring_slots`) global ids and copies of the previous rank's experts, which the sort launch places min-max
  per step up to `host.PREFILL_ABOVE` tokens.
- Tensor-parallel rank, a slice of all 256 experts (`topk_ids` in [0, 256)): GEMM1 over its 512 / 1024 intermediate
  columns; GEMM2 over its 1024 / 2048 hidden rows from the whole gathered intermediate, unnormalized; or the group's
  whole chain.

## Entry points

- `ExpertWeights.from_row_major` / `.from_shuffled`: the kernel layouts once, or views of tensors already in them;
  `w2_shuffled_to_rows_` re-lays w2 in place to the row layout (`w2_rows`) whose decode GEMM2 skips dead K rows.
- `mxfp4_experts` (`host.DISPATCH`), up to 32768 tokens: the sort, then GEMM1, GEMM2 and the combine in one launch
  (`kernel.compile_experts`; one call at a time per device). From 449 tokens, and at 257-448 with 32 local experts (the
  decode RMSNorm order), `prefill` (`host.PREFILL_CONFIG` / `host.SORTED_DECODE_CONFIG`): the many-workgroup sort, both
  GEMMs into sorted rows with per-tile square sums in one launch, a combine that reads each routed row once.
- `relu2_gemm1_mxfp8` / `relu2_gemm2_mxfp8` (`host.TP_GEMM*_CONFIG`): a TP rank's GEMM1 into route-major MXFP8 rows;
  its GEMM2 from those rows or an all-gather's `[tp, routes, 4096 / tp]` K blocks (`kernel._gemm2_tile`'s `gather`).
- `tp.TensorParallelExperts`: a TP group's 1-64-token steps (plus the shared expert's normed rows) in a sort launch and
  one cross-rank launch (`kernel.compile_tp_fused`), every rank ending with whole rows; `poll_errors` never syncs.

## Performance

One MI355X, one TP8 + EP8 rank (32 of 256 experts local), bf16 tokens, graph replay of one layer (1.14 GB of weights,
past the MALL), median us per call; skewed: odds ~ 1 / (rank + 1). T 162-256: 64-column GEMM1 tiles.

| T tokens | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 56.0 | 76.1 | 114.1 | 170.7 | 165.1 | 190.3 | 194.1 | 213.5 | 197.2 |
| skewed | 33.1 | 53.7 | 97.0 | 110.8 | 125.0 | 167.7 | 181.1 | 208.6 | 199.5 |

| T tokens (prefill launches; one call, graph replay, median us) | 576 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| uniform | 229.9 | 233.1 | 284.0 | 377.3 | 635.7 | 1164.2 | 2256.9 |
| skewed | 238.4 | 228.8 | 273.5 | 373.2 | 654.5 | 755.6 | 1998.1 |
| TP GEMM1, uniform, 512 / 1024 cols | - | 111 / 198 | 142 / 229 | 192 / 334 | 292 / 542 | 511 / 993 | - |
| TP GEMM2, uniform, 1024 / 2048 cols | - | 110 / 200 | 130 / 247 | 186 / 339 | 296 / 564 | 529 / 1024 | - |

Limits: up to T 448 the HBM weight stream (T 72 uniform: 28 experts, 1.0 GB, at 88% of the 6.9 TB/s read ceiling). From
T 8192 the prefill GEMMs run at 2.3-2.4 PFLOP/s, MFMA busy 57%, held by the vector memory path (weights straight to
VGPRs plus the activation DMA); the TP GEMM2 at 1.8-2.2 PFLOP/s, at most 2.5% slower on an all-gather's uncached K
blocks. TP8 at T 28: 132 us per layer fused, 174 as GEMM1, all-gather, GEMM2 and combine launches.

## Tests

```bash
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_experts.py   # sweep_dispatch.py: the tile table
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_prefill.py   # sweep_prefill.py: PREFILL_CONFIG
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/sweep_sorted_decode.py   # SORTED_DECODE_CONFIG
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_tp_gemm1.py   # and benchmark_tp_gemm2.py
```
