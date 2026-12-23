# MXFP8 GEMM, N 4096 x K 6144

## What it does
The MXFP8 GEMM of weight shape 4096 x 6144 (the shared-expert gate_up projection), bf16 out. This folder holds the shape's rows, registered with the
dispatcher in [`../mxfp8_common`](../mxfp8_common/README.md) (`gemm._ROUTES`).

## Entry points
- The common entries (`mxfp8_linear`, `mxfp8_gemm`, `mxfp8_gemm_shuffled`, `mxfp8_gemm_prequant`,
  `warmup_mxfp8_gemm_weight`).
- `host.ROWS`: this shape's rows (`gemm.parse_rows`); `host.select`: the row for a row count.

## Performance
One MI355X, graph replay, cold rotating weights (>400 MB), bf16 entry, us median; baseline = vLLM's Triton `tl.dot_scaled` linear.

| M | us | Triton us | vs Triton | roofline us |
|---|---|---|---|---|
| 1 | 6.47 | 11.05 | -41% | 4.00 |
| 16 | 8.90 | 11.35 | -22% | 4.04 |
| 64 | 13.16 | 23.60 | -44% | 4.19 |
| 256 | 19.60 | 30.76 | -36% | 4.80 |
| 1024 | 44.94 | 74.09 | -39% | 10.31 |
| 8192 | 207.73 | 314.15 | -34% | 82.46 |

## Tests
- `python3 -m pytest tests/gemm/mxfp8_common -q`
