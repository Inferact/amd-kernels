# FP8 prefill indexer scorer (32 heads, head dim 128), gfx950

## What it does
MQA logits of ragged prefill rows over staged contiguous FP8 keys, the first half of the GLM-5.4 prefill indexer:
`logit[r, n] = sum_h weights[r, h] * relu(sum_d q_codes[r, h, d] * k_codes[n, d]) * k_scale[n]` for
`ks[r] <= n < ke[r]`. Queries are `float8_e4m3fn [rows, 32, 128]` with fp32 weights already scaled by the query scale,
softmax scale and head scale; keys `float8_e4m3fn [tokens, 128]` and fp32 per-token scales; fp32 logits
`[rows, >= tokens]`. Four query rows share one workgroup, so a key page is read once for four rows; whole 16-key tiles
are stored and tokens past the key array are not written. The contract is `reference.py` (2e-3 of `max(|logit|, 1)`).

## Entry points
- `host.score_rows`: the scorer for a tile of rows; grid sizing is `host.grid_for`.
- `fp8_prefill_topk` (family entry): the per-row top-2048 select over these logits, routed to the dtype-agnostic top-k
  package; `prefill_topk_workspace_bytes` sizes its scratch.

## Performance
Graph replay over key sets larger than the LLC, one idle MI355X, full key windows; `score_rows` us and TFLOP/s.

| rows x keys | us | TFLOP/s |
|---|---|---|
| 512 x 32768 | 133.1 | 1033 |
| 512 x 150000 | 592.6 | 1062 |
| 1024 x 65536 | 487.9 | 1127 |
| 2048 x 32768 | 482.3 | 1140 |

The top-2048 select dominates at short windows (512 x 32768: 54 us) and is ~15% of the 150K-key score.

## Tests
```bash
python3 -m pytest tests/indexer/fp8_prefill_score_d128_h32 -q  # windows, non-page tokens, graph, top-k route
python3 benchmarks/indexer/fp8_prefill_score_d128_h32/benchmark_score.py [--quick]
```
