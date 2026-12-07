# MXFP8 GEMM, N 9856 x K 6144

## What it does
The MXFP8 GEMM of weight shape 9856 x 6144 (TP1 sparse QKV projection), bf16 out. This folder holds the shape's rows,
registered with the dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`). The persistent
4-wave kernel handles `N % 256 == 128` natively through `n_tail` store masking with no weight padding.

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
MI355X graph replay (`M` 16 / 64 / 256 / 1024 / 2048 / 4096 / 8192 / 16384 / 32768): 13.5 / 18.1 / 35.4 / 73.8 / 114.2 /
189.8 / 359.5 / 707.9 / 1418.9 us (up to 2803 TFLOP/s) via native `n_tail` persistent 4-wave.

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common tests/gemm/mxfp8_n9856_k6144 -q`
