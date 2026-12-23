# bf16 GEMM, N 154880 x K 6144 (the TP1 lm_head)

## What it does
`out [M, 154880] = x [M, 6144] @ W^T`, bf16 operands, fp32 sums in ascending K, one bf16 rounding: the full
vocabulary lm_head (GLM-5.4, vocab 154880) at TP1. W layout: `row` (checkpoint layout) or `shuf` (a bit-exact
permutation once at load so one DMA reads 1 KB in one piece); both give the same bits. No split-K, partials or
output atomics; every tile variant gives the same bits (one wave's K-ascending MFMA chain per output). Contract
(`reference.py`): the fp64 product rounded once to bf16; per-row cosine >= 0.99999, rel. L2 <= 1e-3, deterministic.

## Entry points
- `shuffle_weight`, `shuffle_weight_` (in place), `unshuffle_weight`: the `shuf` layout.
- `bf16_gemm_n154880_k6144`: the logits of any row count (launches of 2048 rows), graph-safe, no host sync; an
  `amd_kernels.warm_up` entry (the first call of each layout compiles its tile variants).
- `warmup_bf16_gemm_n154880_k6144`: compile the tile variants before graph capture.
- `supports`: whether a weight is the [154880, 6144] bf16 contiguous weight and there is no bias.

`host.tile_config` picks 4 waves up to 64 rows, 8 waves with K-rotation above.

## Performance
One MI355X, graph replay, shuffled weight (1.9 GB > 256 MB MALL), 100 distinct activation sets, median us;
baseline = vLLM `rocm_unquantized_gemm_impl`.

| M | ours us (TB/s) | vLLM us | speedup |
|---|---|---|---|
| 1 | 323.5 (5.88) | 294.3 | 0.91x |
| 16 | 329.2 (5.78) | 367.9 | 1.12x |
| 64 | 394.9 (4.82) | 382.9 | 0.97x |
| 192 | 526.0 (3.62) | 513.2 | 0.98x |
| 640 | 1338.0 (1.42) | 1212.2 | 0.91x |
| 2048 | 3727.6 (0.51) | 3913.7 | 1.05x |

Small rows use 512 vocabulary tiles of 18-19 groups with 8 waves/workgroup (512 threads, one workgroup per
CU, two full CU rounds); the large kernel uses 605 tiles of 16 groups with 8 waves and K-rotation up to
256 rows. Beats vLLM at M16 and M2048; within 10% at M1/M64/M192/M640.

## Tests
- `python3 -m pytest tests/gemm/bf16_n154880_k6144 -q`
- `python3 benchmarks/gemm/bf16_n154880_k6144/benchmark_gemm.py [M ...]`
