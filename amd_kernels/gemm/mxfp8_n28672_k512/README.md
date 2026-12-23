# MXFP8 GEMM, N 28672 x K 512

## What it does
The MXFP8 GEMM of weight shape 28672 x 512 (the kv_b projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 4.07 | 5.83 | -30% | 2.34 |
| 16 | 4.88 | 6.57 | -26% | 2.47 |
| 64 | 8.50 | 15.81 | -46% | 2.90 |
| 256 | 14.13 | 22.52 | -37% | 4.63 |
| 1024 | 30.75 | 50.30 | -39% | 11.52 |
| 8192 | 208.18 | 340.17 | -39% | 75.89 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
