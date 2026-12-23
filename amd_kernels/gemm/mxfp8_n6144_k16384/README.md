# MXFP8 GEMM, N 6144 x K 16384

## What it does
The MXFP8 GEMM of weight shape 6144 x 16384 (the o_proj projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 23.40 | 28.19 | -17% | 15.98 |
| 16 | 25.17 | 31.03 | -19% | 16.08 |
| 64 | 36.89 | 76.23 | -52% | 16.41 |
| 256 | 60.18 | 128.41 | -53% | 17.75 |
| 1024 | 154.09 | 261.08 | -41% | 41.23 |
| 8192 | 751.63 | 1201.68 | -37% | 329.85 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
