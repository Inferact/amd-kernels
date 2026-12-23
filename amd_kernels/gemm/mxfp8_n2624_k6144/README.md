# MXFP8 GEMM, N 2624 x K 6144

## What it does
The MXFP8 GEMM of weight shape 2624 x 6144 (the fused qkv_a projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 6.13 | 10.49 | -42% | 2.56 |
| 16 | 10.36 | 10.66 | -3% | 2.60 |
| 64 | 12.73 | 20.43 | -38% | 2.73 |
| 256 | 21.85 | 24.99 | -13% | 3.25 |
| 1024 | 39.36 | 67.23 | -41% | 6.60 |
| 8192 | 230.73 | 269.50 | -14% | 52.83 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
