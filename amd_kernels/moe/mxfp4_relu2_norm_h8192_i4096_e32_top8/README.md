# MXFP8 x MXFP4 ReLU² routed experts with per-expert output RMSNorm, H8192 I4096 top8 (gfx950)

## What it does

The routed experts of a 256-expert top-8 MoE with gate-only ReLU² experts, each expert's output RMS-normalized with its
own scale before the weighted top-k sum (Amazon Ergo); hidden 8192, intermediate 4096, FlyDSL only. Two splits:
- an expert-parallel rank: 32 local experts (the weights' first dimension, up to 64); GEMM1, GEMM2 and the combine;
- a tensor-parallel rank, every one of the 256 experts sliced: GEMM1 over its 512 / 1024 intermediate columns, and
  GEMM2 over its 1024 / 2048 hidden rows from the whole gathered intermediate, unnormalized; or the group's whole chain.

Weights MXFP4 (e2m1 + e8m0 per 32 K) in AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` layouts with
`gate_up=False`; activations MXFP8 (e4m3 + e8m0 per 32) or bf16 (quantized in the routing launch). Per route: GEMM1 on
the scaled FP4 x FP8 MFMA (fp32), `relu(g)^2` in fp32, requantized to MXFP8 in the GEMM1 epilogue, GEMM2, one bf16
rounding. The combine normalizes each slot over its row (`bf16(y * rsqrt(mean(y^2) + eps) * scale)`), weights it and
sums a token's 8 slots in slot order (fp32). No output atomics: runs are bitwise repeatable, graph replay equals eager.
Contract: `reference.py`. EP: local `topk_ids` (outside [0, E) contributes zero), FP32 `topk_weights` and `norm_scale
[E, 8192]`, out bf16 `[n, 8192]` or the unnormalized slots. TP: `topk_ids` in [0, 256).

## Entry points

- `ExpertWeights.from_row_major` / `.from_shuffled`: the checkpoint tensors in the kernel layouts, or views.
- `mxfp4_experts`: up to 32768 tokens; with 32 local experts the 257-448 token path uses sorted GEMMs with the decode
  RMSNorm reduction order. `kernel.compile_experts` / `host.DISPATCH`: GEMM1, GEMM2 and the combine in one launch after
  the sort; one call at a time per device. `prefill` / `host.PREFILL_CONFIG`: the many-workgroup sort, both GEMMs into
  sorted rows with per-tile square sums in one launch, a combine that reads each routed row once.
- `relu2_gemm1_mxfp8` / `relu2_gemm2_mxfp8` (`host.TP_GEMM*_CONFIG`): a TP rank's GEMM1 into route-major MXFP8 rows;
  its GEMM2 from those rows or an all-gather's `[tp, routes, 4096 / tp]` K blocks (`kernel._gemm2_tile`'s `gather`).
- `tp.TensorParallelExperts`: a TP group's 1-64-token steps (plus the shared expert's normed rows) in a sort launch and
  one cross-rank launch (`kernel.compile_tp_fused`), every rank ending with whole rows; `poll_errors` never syncs.

## Performance

One MI355X, one TP8 + EP8 rank (32 of 256 experts local), bf16 tokens, graph replay over 8 layers of distinct weights
(cold: 9 GB rotated), median us per layer; skewed: odds ~ 1 / (rank + 1) over the 256 experts.

| T tokens | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 48.8 | 71.8 | 108.9 | 153.6 | 171.1 | 192.1 | 194.1 | 204.0 | 232.2 |
| skewed | 47.8 | 56.3 | 81.9 | 119.0 | 141.3 | 175.3 | 192.4 | 224.1 | 225.5 |

| T tokens (prefill launches; one call, graph replay, median us) | 576 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|
| uniform | 229.9 | 233.1 | 284.0 | 377.3 | 635.7 | 1164.2 | 2256.9 |
| skewed | 238.4 | 228.8 | 273.5 | 373.2 | 654.5 | 755.6 | 1998.1 |
| TP GEMM1, uniform, 512 / 1024 cols | - | 111 / 195 | 142 / 229 | 192 / 332 | 289 / 537 | 511 / 976 | - |
| TP GEMM2, uniform, 1024 / 2048 cols | - | 111 / 199 | 130 / 240 | 187 / 338 | 300 / 564 | 536 / 1033 | - |

Limits: up to T 448 the HBM weight stream; T 72 uniform reads 29.4 experts (1.05 GB) at 5.95 TB/s, 86% of the 6.9 TB/s
pure-read ceiling. From T 8192 the prefill GEMMs run at 2.3-2.4 PFLOP/s, MFMA busy 57%, held by the vector memory path
(weights straight to VGPRs plus the activation DMA). The TP GEMM2 reaches 1.8-2.1 PFLOP/s from T 8192, within 1.5% on an
all-gather's uncached K blocks of its time on rows; its XCD-contiguous tile order is worth 1.6x at 1024 columns and T
8192. TP8 at T 28: 132 us per layer fused, 174 as GEMM1, all-gather, GEMM2 and combine launches.

## Tests

```bash
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_experts.py   # sweep_dispatch.py: the tile table
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_prefill.py   # sweep_prefill.py: PREFILL_CONFIG
```
