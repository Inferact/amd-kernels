# MXFP8 x MXFP8 MoE H6144 I2048 E32 top8 with an MXFP8 shared expert (gfx950)

## What it does

One EP8 rank's MoE block, FlyDSL only: FP32 sigmoid router with correction bias and top-8 (normalized
weights times the routed scale, default 2.5), MXFP8 x MXFP8 routed experts (H 6144, local E 32,
I 2048, top-8, standard SwiGLU `silu(g) * u`, no clamp) and an MXFP8 shared expert (H 6144, I 2048,
same standard SwiGLU). Input: normed BF16 `[M, 6144]`, contiguous, M 1-87381.

Routed weights and scales use the dense/shared MXFP8 layouts of `gemm.mxfp8_common`
(`[N/16][K/128][4][16][16B]` for weights, `[N/32][K/256][4][16][2][2]` bytes for e8m0 scales), with
gate/up tile pairs interleaved within each expert (`W13` 16-row blocks ordered gate,up,gate,up; `W2`
unchanged). The activation
quant is MXFP8 e8m0 (ceil_pow2(amax/448), floor 1) per 32 elements, GEMM1's intermediate quant is the
same rule from f32 standard SwiGLU directly to sorted rows, and each slot is rounded to BF16 once
before the fixed-order fp32 sum with the shared expert. No output atomics; deterministic and
graph-replay safe. The torch contract (`reference.py`) bounds routed rel. L2 under 4e-3 and shared
per-row cosine >= 0.999.

Dispatch is by token count: at most 32 rows use the 16-row direct MXFP8 small-tile GEMM1 (kw4,
pf4, k-wave LDS reduction) with the bm16 GEMM2 (tn128, pf3; mapped EP sparse calls at 12-27 tokens
use the wider tn512 tile). Above 32 rows the routed path uses the fast tiles (activation rows and
scales streamed through an LDS ring, weight loads interleaved between MFMAs, BF16 GEMM2 store
tile). Regular routing uses bm32 to 80 rows, bm64 to 300, bm128 above; sparse local-slot routing
expects ~n/32 valid pairs per expert, so it uses bm32 to 640, bm64 to 1280 and bm128 above. Fast
GEMM1 is pf3/r3 with nwv2 for bm32 and pf2/r3 with nwv4 for bm64/bm128, no hot-adjacency branch,
gate/up-interleaved weights; fast GEMM2 is tn128 (tn256 at >=4096 rows), pf2/r3, nwv4, no hot
branch. The shared expert uses
`gemm.mxfp8_common` with explicit configs by M (<=128, <=640, <=1024, above).

Adapted from the same project's `mxfp4_h6144_i2048_e32_top8` (dispatch, sort, reduce, shared expert,
fast-tile scheduling) and `mxfp4_h6144_i768_e128_top4/shared_gemm1_a8w8.py` /
`shared_gemm2_a8w8.py` (MXFP8 MFMA operand and scale layout); attribution headers are kept in each
file.

## Entry points

- `MoeWeights.from_row_major`: router, correction bias, routed MXFP8 weights/scales and optional
  `SharedWeights` in kernel layouts (once, before graph capture).
- `SharedWeights.from_row_major`: shared expert MXFP8 weights/scales preshuffled for the MXFP8 GEMM.
- `route`: sigmoid top-8 ids and weights; `mxfp8_moe_routed`: routed slots `[M, 8, H]` BF16.
- `mxfp8_moe_local(x, w, topk_weights=, topk_ids=, expert_map=None, out=None)`: sparse local-slot
  routed entry for EP. Without `expert_map`, `topk_ids` are local ids (0..31; negative or
  out-of-range slots are dropped). With `expert_map` (global expert count -> local id or <0),
  `topk_ids` are global ids and the global-to-local lookup happens inside the sort and masked
  reduce kernels, with no separate id-map launch. Invalid/unmapped slots are dropped before GEMM
  work; valid slots are summed in fixed slot order. Writes BF16 `[M, H]` directly into `out` when
  given (no output copy), otherwise allocates. A warm-up entry covers both local and mapped modes at
  `WARM_UP_TOKENS`; invalid-id rows produce zero.
- `mxfp8_moe`: the full block, reduced BF16 `[M, H]` or `(routed slots, shared)` partials; a
  `warm_up` entry that compiles every variant of the mode at `WARM_UP_TOKENS`.
- `warm_up_mxfp8_moe`: warm the reduced (and with `partials` the partials / `local` sparse) mode;
  `unsupported_reason`.

## Performance

MI350X graph replay, median us per call (100 input copies to 2048 rows, 16 above; 7 rounds x 10
replays), synthetic weights; `benchmarks/moe/mxfp8_h6144_i2048_e32_top8/benchmark_moe.py`.

| M | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 640 | 641 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w8a8 routed | 59.4 | 203.1 | 214.2 | 219.9 | 229.1 | 252.7 | 317.3 | 407.3 | 493.0 | 494.2 | 608.3 | 1042.5 | 1791.4 | 3426.5 |

EP8 local-slot pattern (`benchmark_sparse.py`: global top-8 over 256 mapped to local 0..31, ~1/8
valid slots, one row per valid slot; `mxfp8_moe_local` includes fused global-to-local id mapping
inside sort and masked reduce kernels, plus in-place BF16 output):

| M | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 640 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EP8 sparse (mapped, out) | 27.0 | 37.0 | 93.5 | 159.1 | 205.9 | 227.0 | 232.9 | 241.4 | 246.4 | 266.8 | 333.3 | 443.2 | 693.1 |

Sparse row blocks follow the expected local pairs (~n/32 per expert): `bm=16` up to 32 rows,
`bm=32` up to 640 rows, `bm=64` to 1280, and `bm=128` above. `mxfp8_quant_and_pack` and optional
`x_quant=(xq, xs)` on `mxfp8_moe_local` allow DP+EP callers to quantize local tokens once before
all-gather and skip redundant post-gather quantization.

## Tests

```bash
python3 -m pytest tests/moe/mxfp8_h6144_i2048_e32_top8 -q
python3 benchmarks/moe/mxfp8_h6144_i2048_e32_top8/benchmark_moe.py
python3 benchmarks/moe/mxfp8_h6144_i2048_e32_top8/benchmark_sparse.py
```
