# MXFP8 GEMM, N 4096 x K 2048

## What it does
The MXFP8 GEMM of weight shape 4096 x 2048 (the indexer wq_b projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 3.88 | 5.63 | -31% | 1.33 |
| 16 | 4.95 | 6.56 | -25% | 1.36 |
| 64 | 8.01 | 12.59 | -36% | 1.45 |
| 256 | 9.63 | 13.04 | -26% | 1.81 |
| 1024 | 20.49 | 26.78 | -24% | 3.44 |
| 8192 | 81.55 | 112.03 | -27% | 27.49 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
