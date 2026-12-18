# MXFP8 GEMM, N 24576 x K 6144

## What it does
The MXFP8 GEMM of weight shape 24576 x 6144 (TP1 dense MLP gate/up projection), bf16 out. This folder holds the
shape's rows, registered with the dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
Decode rows cover M 1-384; persistent 4-wave covers M 385-65536.

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
