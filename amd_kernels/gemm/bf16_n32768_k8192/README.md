# bf16 GEMM, N 32768 x K 8192 (the TP8 lm_head vocabulary shard)

## What it does
`out [M, 32768] = x [M, 8192] @ W^T`, bf16 operands, fp32 sums in ascending K, one bf16 rounding or (fp32 `out`, for an
fp32 lm_head) none: rank r's vocabulary shard of the Ergo lm_head (`lm_head.weight` bf16 [262144, 8192] at TP8, rows
[32768 r, 32768 (r + 1)), 537 MB, read once per call). One tensor serves the target lm_head (verify rows, 7-288) and the
DSpark draft lm_head (requests x k rows). W layout: `row` (the checkpoint's shard) or `shuf` (a bit-exact permutation
once at load, so one DMA reads 1 KB in one piece; `row` is about 20 us slower, it is kept for tests and unshuffled
callers); both give the same bits. No split-K, partials or output atomics; every tile variant and row count gives a row
the same bits. Contract (`reference.py`): the fp64 product rounded once to bf16; per-row cosine >= 0.99999, rel. L2 <=
1e-3, deterministic; an fp32 `out` holds the same sums unrounded (rel. L2 <= 1e-5). Caller:
`sampling/rejection_synthetic_sharded_v262144_ranks8` reads the local shard rows it writes (no all-gather).

## Entry points
- `shuffle_weight`, `shuffle_weight_` (in place), `unshuffle_weight`: the `shuf` layout; replace the parameter once
  before graph capture (the draft lm_head aliases it, so both heads must call this GEMM).
- `bf16_gemm_n32768_k8192`: the logits of any row count (launches of 320 rows), graph-safe, no host sync; `out` may be
  a column slice of a wider row-major tensor. An `amd_kernels.warm_up` entry.
- `warmup_bf16_gemm_n32768_k8192`: compile the variants of one layout and output dtype, explicitly.
- `supports`: whether a weight is the [32768, 8192] bf16 contiguous shard and there is no bias.
- Routed by `gemm/bf16_gemm_common` (`bf16_gemm`, key (32768, 8192)); `host.tile_config` picks the tile by rows.

## Performance
One MI355X, graph replay of 20 calls on 20 activation sets over 2 weight copies (1.07 GB > MALL: HBM every call),
7 alternated rounds, median us. vLLM = vLLM's unquantized GEMM on the row-major shard (bf16 out) and its fp32
lm_head projection `torch.mm(x, W.t(), out_dtype=torch.float32)` (fp32 out).
Floor = 537 MB at the measured 6.94 TB/s pure read stream = 77.4 us.

| M | 7 | 14 | 28 | 56 | 72 | 96 | 112 | 144 | 160 | 192 | 224 | 256 | 288 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM, bf16 out | 118.8 | 87.6 | 119.6 | 87.2 | 128.3 | 90.5 | 93.6 | 134.0 | 134.3 | 128.0 | 130.3 | 142.8 | 163.2 |
| this, bf16 out | 81.5 | 81.5 | 81.2 | 83.1 | 85.2 | 86.9 | 91.5 | 101.6 | 103.8 | 114.3 | 129.6 | 140.3 | 159.7 |
| vLLM, fp32 out | 88.2 | 88.3 | 120.3 | 88.0 | 123.8 | 88.0 | 98.7 | 109.4 | 111.0 | 128.9 | 135.1 | 145.4 | 166.2 |
| this, fp32 out | 81.4 | 80.8 | 81.3 | 83.8 | 85.7 | 87.9 | 92.0 | 103.7 | 106.7 | 116.7 | 132.5 | 144.9 | 163.7 |
| this / floor (bf16 out) | 1.05 | 1.05 | 1.05 | 1.07 | 1.10 | 1.12 | 1.18 | 1.31 | 1.34 | 1.48 | 1.68 | 1.81 | 2.06 |

Up to ~100 rows the weight stream (6.3-6.6 TB/s, 91-95 % of the read ceiling). Above, the per-CU operand path
(global -> LDS DMA of the activation block, M x 128 B per 64-K block on every CU, plus the ds_reads of 8 waves) sets
the time: it grows linearly with M (~0.36 us per row); MFMA alone would be 61 us at 288 rows.

## Tests
- `python3 -m pytest tests/gemm/bf16_n32768_k8192 -q`
- `python3 benchmarks/gemm/bf16_n32768_k8192/benchmark_gemm.py [--fp32] [M ...]`
