# bf16 GEMM, N 32768 x K 8192 (the TP8 lm_head vocabulary shard)

## What it does
`out [M, 32768] = x [M, 8192] @ W^T`, bf16 operands, fp32 sums in ascending K, one bf16 rounding: rank r's vocabulary
shard of the Ergo lm_head (`lm_head.weight` bf16 [262144, 8192] at TP8, rows [32768 r, 32768 (r + 1)), 537 MB, read
once per call). One tensor serves the target lm_head (verify rows, 7-288) and the DSpark draft lm_head (requests x k
rows). W layout: `row` (the checkpoint's shard) or `shuf` (a bit-exact permutation once at load, so one DMA reads 1 KB
in one piece; `row` is about 20 us slower, it is kept for tests and unshuffled callers); both give the same bits. No
split-K, partials or output atomics; every tile variant and row count gives a row the same bits. Contract
(`reference.py`): the fp64 product rounded once to bf16; per-row cosine >= 0.99999, rel. L2 <= 1e-3, deterministic.
Caller: `sampling/rejection_synthetic_sharded_v262144_ranks8` reads the local shard rows it writes (no all-gather).

## Entry points
- `shuffle_weight`, `shuffle_weight_` (in place), `unshuffle_weight`: the `shuf` layout; replace the parameter once
  before graph capture (the draft lm_head aliases it, so both heads must call this GEMM).
- `bf16_gemm_n32768_k8192`: the logits of any row count (launches of 320 rows), graph-safe, no host sync; `out` may be
  a column slice of a wider row-major tensor. An `amd_kernels.warm_up` entry.
- `warmup_bf16_gemm_n32768_k8192`: compile the variants of one layout, explicitly.
- `supports`: whether a weight is the [32768, 8192] bf16 contiguous shard and there is no bias.
- Routed by `gemm/bf16_gemm_common` (`bf16_gemm`, key (32768, 8192)); `host.tile_config` picks the tile by rows.

## Performance
One MI355X, graph replay of 20 calls on 20 activation sets over 2 weight copies (1.07 GB > MALL: HBM every call),
7 alternated rounds, median us. vLLM = vLLM's unquantized GEMM on the row-major shard.
Floor = 537 MB at the measured 6.94 TB/s pure read stream = 77.4 us.

| M | 7 | 14 | 28 | 56 | 72 | 96 | 112 | 144 | 160 | 192 | 224 | 256 | 288 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM | 119.3 | 88.8 | 119.8 | 87.6 | 129.1 | 89.6 | 93.5 | 134.8 | 135.6 | 126.3 | 131.2 | 143.7 | 160.8 |
| this | 82.0 | 81.7 | 81.8 | 83.0 | 85.1 | 86.0 | 90.7 | 100.4 | 102.6 | 114.1 | 128.5 | 138.0 | 157.0 |
| this / floor | 1.06 | 1.06 | 1.06 | 1.07 | 1.10 | 1.11 | 1.17 | 1.30 | 1.33 | 1.48 | 1.66 | 1.78 | 2.03 |

Up to ~100 rows the weight stream (6.3-6.6 TB/s, 91-95 % of the read ceiling). Above, the per-CU operand path
(global -> LDS DMA of the activation block, M x 128 B per 64-K block on every CU, plus the ds_reads of 8 waves) sets
the time: it grows linearly with M (~0.36 us per row); MFMA alone would be 61 us at 288 rows.

## Tests
- `python3 -m pytest tests/gemm/bf16_n32768_k8192 -q`
- `python3 benchmarks/gemm/bf16_n32768_k8192/benchmark_gemm.py [M ...]`
