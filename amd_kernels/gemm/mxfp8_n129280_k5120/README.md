# MXFP8 GEMM, N 129280 x K 5120 (the lm_head on an MXFP8 copy of its weight)

## What it does
`out [M, 129280] = x [M, 5120] @ W^T`, bf16 out: the full-vocabulary lm_head of a rank (vocabulary replicated) on an
MXFP8 copy of `lm_head.weight` (E4M3 codes + E8M0 per-32 scales, 0.66 GB). This folder holds the shape's rows,
registered with the dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`); the contract is
`mxfp8_common/reference.py`. The activation arrives as row-major codes from a fused norm + quant producer
([`norm/rmsnorm_mxfp8_h5120`](../../norm/rmsnorm_mxfp8_h5120/README.md)) or through the bf16 entry's quantizer.

## Entry points
- The common entries: `mxfp8_gemm` (row-major codes), `mxfp8_linear` (bf16 activation), `preshuffle_mxfp8_weight`,
  `warmup_mxfp8_gemm_weight`.
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay of 16 distinct activation sets per path, one weight copy (0.66 / 1.32 GB, above the 256 MB
MALL: HBM on every call), A B B A, median of 5 rounds, us per call. `mxfp8_gemm` on row-major codes made before timing
(the fused norm + quant producer's output); baseline vLLM's `rocm_unquantized_gemm_impl` on the bf16 weight.

| M | 1 | 32 | 64 | 128 | 192 | 256 | 320 | 384 | 448 | 512 | 640 | 768 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| this | 124.9 | 128.4 | 136.1 | 139.6 | 151.0 | 158.4 | 245.1 | 253.0 | 260.7 | 269.3 | 366.4 | 383.5 | 501.2 |
| vLLM bf16 | 190.3 | 198.2 | 208.8 | 250.1 | 247.4 | 291.7 | 351.4 | 427.1 | 481.4 | 568.6 | 643.5 | 786.4 | 973.7 |

1.4-2.1x faster. Up to 256 rows (one 256-row tile) the weight stream bounds it (0.66 GB in 125-158 us); each further
256-row tile adds ~100 us of MFMA work.

## Tests
- `python3 -m pytest tests/gemm/mxfp8_n129280_k5120 tests/gemm/mxfp8_common/test_shape_folders.py -q`
- `python3 benchmarks/gemm/mxfp8_n129280_k5120/benchmark_gemm.py [M ...]`
