# Sparse MLA decode, 64 heads x (latent 512 + RoPE 64), e4m3 KV, bf16 latent output

## What it does
Decode and prefill sparse MLA attention of GLM-5.4 at TP1/DP8: 64 query heads, one KV head, q and KV rows of 576 e4m3
bytes (512 latent dims that are also V, then 64 RoPE dims), one per-tensor fp32 `q_scale` and `kv_scale`, per query row
a ragged main key list (the 128-key causal window) and an extra key list (the top-2048 prefix), both as one key set; an
optional per-head fp32 attention sink joins the softmax denominator as a key without a value. The epilogue rounds
O / sum to bf16 `[rows, 64, 512]` (no inverse RoPE, no MXFP8 quant); a row with no key gets zeros. Up to 2176 keys per
row, 1..8192 rows, 32/64/128-key cache blocks, a padded page pitch or flat caches. Deterministic (no atomics into
outputs), graph-safe. `reference.py`: fp64 attention over the exact e4m3 values; cosine >= 0.999 per row (single e4m3 P,
default `p_terms=1`, like the baseline; `p_terms=2` adds an e4m3 residual term and reaches >= 0.9999). Each row's heads
split over `64 / hg` workgroups (`hg` = 16, 32, 64): 16 heads up to 20 rows, 32 up to 128, 64 persistent above; a few
rows split their key tiles over up to 8 workgroups whose fp32 partials `compile_combine` sums in a fixed split order.

## Entry points
- `sparse_mla_decode` (`@warm_up.entry`): the attention; `p_terms=1` (default) or 2, `splits=S` (default by row count),
  `hg=`, `wgs=` test knobs.
- `supports_sparse_mla_decode`: whether the inputs fit (gfx950, 64 heads, 576-byte e4m3 rows, <= 2176 keys per row).

Dispatch: `host.plan_hg` (head group by row count), `host.plan_splits` (key splits when the rows leave CUs idle),
`host.plan_wgs` (persistent grid).

## Performance
One MI350X, graph replay of 32 (8, 4, 2 for large prefills) distinct launches over pools larger than the MALL, 128-key
window + top-2048 list, A B B A min-of-passes, us per launch; baseline AITER's gfx950 fp8_scalar Gluon `sparse_mla_fwd`
with `dot_precision="fp8"` and the `extra_kv` two-loop path.

| rows | AITER us | ours us | x |
|---|---|---|---|
| 1 | 20.9 | 13.9 | 1.50 |
| 4 | 20.6 | 15.0 | 1.37 |
| 8 | 20.2 | 17.1 | 1.18 |
| 16 | 22.0 | 21.7 | 1.01 |
| 32 | 28.9 | 28.3 | 1.02 |
| 64 | 35.7 | 36.7 | 0.97 |
| 128 | 52.3 | 50.9 | 1.03 |
| 256 | 84.1 | 66.6 | 1.26 |
| 1024 | 332.3 | 270.1 | 1.23 |
| 2048 | 661.4 | 538.7 | 1.23 |
| 4096 | 1307.9 | 1081.0 | 1.21 |
| 8192 | 2648.4 | 2162.4 | 1.22 |

At 1..64 rows the split-K + combine fills the 256 CUs; at 256+ rows the persistent 64-head path runs one workgroup
per row and the key loop dominates. `p_terms=2` costs ~15-20% at 256+ rows.

## Tests
```bash
python3 -m pytest tests/attention/sparse_mla_decode_fp8kv_h64_kv512_rot64 -q
python3 benchmarks/attention/sparse_mla_decode_fp8kv_h64_kv512_rot64/benchmark_decode.py
```
Served rows 1..140, edge key counts up to 2176, blocks, pitch, flat caches, window-only, no sink, peaked/flat scores,
saturation, padding rows, the three head-group kernels, two-term P, bitwise repeats, graph replay into NaN-filled
outputs, the warm-up.
