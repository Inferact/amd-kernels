# MXFP8 GEMM, N 16384 x K 2048

## What it does
The MXFP8 GEMM of weight shape 16384 x 2048 (the q_b projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 7.41 | 11.95 | -38% | 5.33 |
| 16 | 8.39 | 13.36 | -37% | 5.41 |
| 64 | 11.43 | 36.64 | -69% | 5.69 |
| 256 | 20.69 | 43.18 | -52% | 6.78 |
| 1024 | 43.20 | 94.21 | -54% | 13.74 |
| 8192 | 288.62 | 425.07 | -32% | 109.95 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
