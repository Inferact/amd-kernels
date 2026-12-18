# ReLU² MLP shard, hidden 8192: up + ReLU², down for decode rows (bf16 or MXFP8 weights)

## What it does

One TP rank's gate-only ReLU² MLP: `out = bf16(act w2^T)`, `act = bf16(relu(bf16(x w1^T))^2)` for 1-288 bf16 rows,
the rank's partial that the caller all-reduces. Shapes: Ergo's shared expert at TP8 (I 1024, w1 [1024, 8192], w2
[8192, 1024]) and its layer-0 dense FFN (I 4096). Two launches: up with the ReLU² epilogue (intermediate in the packed
layout the down kernel reads) and down. Weights: bf16 in the MFMA tile layout (`pack_weight`), or for the shared
expert MXFP8 (e4m3 + e8m0 per 32 K, `quantize_mxfp8` + `pack_mxfp8_weight`) dequantized to bf16 in registers (W8A16).
Contract (`reference.py`): fp64 products, `up` rounded to bf16 before ReLU², the square rounded once (as stock
`relu_().square_()`); out per-row cosine >= 0.99999, relative L2 <= 1e-3; deterministic bits (split-K partials
summed in split order by the last workgroup, tickets only count). MXFP8: the same contract against the dequantized
weights.

## Entry points

- `pack_weight`, `quantize_mxfp8`, `pack_mxfp8_weight`: the load-time weight layouts.
- `Relu2MlpWorkspace`: partial-sum slab, tickets and the packed intermediate of one stream (bf16 or `fp8`).
- `relu2_mlp`: the rank's partial output; graph safe; the first call warms every row tier up (`amd_kernels.warm_up`).
- `host.up_relu2`, `host.down`: its two launches. `host.TIERS` / `TIERS_FP8`: the tile per row tier.

## Performance

One MI355X, graph replay over rotated cold weight copies (> 768 MB), median us per call. Stock = vLLM
`rocm_unquantized_gemm_impl` (up, down) + `relu_().square_()`.

| rows | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 |
|---|---|---|---|---|---|---|---|---|---|
| I 1024 stock | 19.16 | 19.19 | 22.23 | 24.68 | 23.41 | 25.69 | 28.66 | 32.43 | 32.85 |
| I 1024 bf16 | 10.63 | 10.68 | 12.40 | 14.98 | 18.15 | 22.12 | 23.44 | 31.22 | 33.98 |
| I 1024 MXFP8 | 8.77 | 9.01 | 10.52 | 12.19 | 16.07 | 19.57 | 20.40 | 28.40 | 31.52 |
| I 4096 stock | 32.84 | 33.93 | 36.65 | 42.64 | 49.88 | 51.53 | 61.57 | 66.18 | 79.89 |
| I 4096 bf16 | 26.18 | 25.93 | 30.21 | 37.55 | 41.75 | 50.10 | 57.48 | 70.21 | 83.75 |

## Tests

- `python3 -m pytest tests/decoder/bf16_relu2_mlp_h8192 -q` (1 GPU)
- `python3 benchmarks/decoder/bf16_relu2_mlp_h8192/benchmark_mlp.py --inter 1024|4096` (1 GPU, needs vLLM)
