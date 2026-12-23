# MXFP4 MoE H6144 I2048 E32 top8 with an MXFP8 shared expert (gfx950)

## What it does

One EP8 rank's MoE block, FlyDSL only: FP32 sigmoid router with correction bias and top-8 (normalized
weights times the routed scale, default 2.5), MXFP4 x MXFP4 routed experts (H 6144, local E 32,
I 2048, top-8, standard SwiGLU `silu(g) * u`, no clamp) and an MXFP8 shared expert (H 6144, I 2048,
same standard SwiGLU). Input: normed BF16 `[M, 6144]`, contiguous, M 1-87381. Routed weights and scales
use ROCm/aiter's `shuffle_weight (16, 16)` (a gate/up-separated copy for the prefill kernels, a
gate/up-interleaved copy for the small-tile kernels) and gate/up-interleaved `e8m0_shuffle` scales;
the activation quant is MXFP4 with Quark-even e8m0 per 32, GEMM1's intermediate quant is the same rule
from f32, and each slot is rounded to BF16 once before the fixed-order fp32 sum with the shared expert.
No output atomics; deterministic and graph-replay safe. The torch contract (`reference.py`) bounds
routed rel. L2 under 4e-3 and shared per-row cosine >= 0.999. Dispatch is by token count: at most 32
rows use the 16-row small-tile GEMM1 with the bm16 LDS-ring GEMM2; 33-80 rows use bm32, 81-300 bm64
and 301-448 bm128 LDS-ring fast tiles (activation rows and scales streamed through an LDS ring, weight
loads interleaved between MFMAs, cached expert weight loads for repeated blocks, BF16 GEMM2 store
tile; the `mxfp4_h5120_i2304_e48_top6` design adapted to MXFP4 activations and standard SwiGLU);
449-1536 rows use the persistent prefill chain on 128-row blocks and above it on 256-row blocks
(routing sort, scale sort + tile map, GEMM1, GEMM2). The shared expert uses `gemm.mxfp8_common` with
explicit configs by M (<=128, <=640, <=1024, above).

## Entry points

- `MoeWeights.from_row_major`: router, correction bias, routed MXFP4 weights/scales and optional
  `SharedWeights` in kernel layouts (once, before graph capture).
- `SharedWeights.from_row_major`: shared expert MXFP8 weights/scales preshuffled for the MXFP8 GEMM.
- `route`: sigmoid top-8 ids and weights; `mxfp4_moe_routed`: routed slots `[M, 8, H]` BF16.
- `mxfp4_moe`: the full block, reduced BF16 `[M, H]` or `(routed slots, shared)` partials; a
  `warm_up` entry that compiles every variant of the mode at `WARM_UP_TOKENS`.
- `warm_up_mxfp4_moe`: warm the reduced (and with `partials` the partials) mode; `unsupported_reason`.

## Performance

MI350X graph replay, median us per call (100 input copies to 2048 rows, 16 above; 7 rounds x 10
replays), synthetic weights; `benchmarks/moe/mxfp4_h6144_i2048_e32_top8/benchmark_moe.py`.
Baseline is AITER `fused_moe` on the same shape and inputs (standard SwiGLU, MXFP4 activation; AITER's
MXFP8-activation path declines this shape via its heuristic).

| M | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 640 | 641 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| routed | 32 | 100 | 106 | 111 | 114 | 127 | 166 | 224 | 237 | 237 | 296 | 491 | 870 | 1640 |
| full block | 93 | 158 | 168 | 174 | 186 | 233 | 312 | 388 | 429 | 432 | 540 | 835 | 1283 | 2354 |
| shared | 20 | 22 | 22 | 23 | 27 | 40 | 53 | 71 | 75 | 77 | 84 | 128 | 208 | 404 |
| AITER | 43 | 102 | 110 | 114 | 120 | 147 | 199 | 313 | 372 | 369 | 550 | 644 | 1183 | 2331 |

## Tests

```bash
python3 -m pytest tests/moe/mxfp4_h6144_i2048_e32_top8 -q
python3 benchmarks/moe/mxfp4_h6144_i2048_e32_top8/benchmark_moe.py
```
