# Sparse MLA decode, 64 heads x d512, e4m3 KV, inverse-RoPE MXFP8 output

## What it does
Decode attention of DeepSeek-V4.1-Flash at DEP8 (64 query heads, one KV head, head dim 512 = 448 nope + 64 RoPE dims):
each query row attends a ragged main list (SWA, <= 128 keys) followed by an extra list (top-512 compressed keys) as one
key set, with the attention sink as a key without a value. Q and KV are per-tensor e4m3
(`rope_fp8_kv_insert_h64_d512_rot64` writes both); the scales enter as `q_scale * kv_scale * softmax_scale`. The
epilogue rounds O / sum to bf16, applies the inverse GPT-J RoPE to dims 448..511 at `positions`, and quantizes MXFP8:
e4m3 codes `[T, 8 * 4096]` + row-major uint8 E8M0 scales `[T, 8 * 128]` (1 x 32 blocks), exactly the activation of
`gemm/mxfp8_grouped_g8_n1024_k4096` (`grouped_gemm`): no cast / quant launch between the two. `out_bf16=` (no RoPE) is
the test mode. A row with no key gets zeros. <= 1024 keys per row, 16..768 rows (mixed 1..6 per request), block sizes
32/64/128, padded page pitch. Deterministic (no atomics into outputs), graph-safe. `reference.py`: fp64 attention, the
inverse RoPE and `quantize_mxfp8` reference; cos >= 0.99999 (P as two e4m3 terms), exact MXFP8 bytes given the same
bf16. Each row's heads split over `64 / hg` workgroups (`hg` = 16, 32, 64 by row count: 64 rows or fewer, 128 or fewer,
more), so a few rows use many CUs and no split-KV combine runs; the 64-head kernel is persistent (a workgroup runs
several rows in a row; a row of 4+ tiles loads the next row's first two tiles, whose QK runs under its epilogue).
Large scores (q codes saturated at 448, scales of 8-1000, softmax scores of hundreds of nats) give finite outputs with
no NaN code or 255 scale, within 3% relative L2 error per head of the fp64 reference (the MXFP8 quantization; the
served path up to 7%).

## Entry points
- `sparse_mla_decode` (`@warm_up.entry`): the attention + epilogue; `p_terms=1` (one e4m3 P, cosine ~0.9997 like the
  baseline, 10-15% faster); `hg=`, `wgs=` are test knobs; `splits=S` is a key-range split with a fixed-order combine
  (slower).
- `supports_sparse_mla_decode`: whether the inputs fit (gfx950, 64 heads, e4m3, 512-byte rows).

Dispatch: `host.plan_hg` (head group by row count), `host.plan_wgs` (persistent grid; 2+ rows a workgroup: overlap).

## Performance
One MI355X (shared); graph replay of 100 distinct launches (window 128 + top-512, 80% of the list shared inside a
request), A B B A, two passes, us; `served`: the path the caller runs otherwise (Triton sparse MLA + cast / quant).

| T | served us | ours us | x | p_terms=1 us | x |
|---|---|---|---|---|---|
| 16 | 17.3 | 12.9 | 1.34 | 12.3 | 1.41 |
| 32 | 18.7 | 13.4 | 1.40 | 12.8 | 1.46 |
| 48 | 18.9 | 13.5 | 1.40 | 13.0 | 1.45 |
| 64 | 20.7 | 13.6 | 1.52 | 13.0 | 1.59 |
| 96 | 21.0 | 15.3 | 1.37 | 15.0 | 1.40 |
| 128 | 21.5 | 15.6 | 1.38 | 15.3 | 1.40 |
| 192 | 27.3 | 21.3 | 1.28 | 19.7 | 1.39 |
| 256 | 28.2 | 22.3 | 1.26 | 20.3 | 1.39 |
| 384 | 45.3 | 37.2 | 1.22 | 33.8 | 1.34 |
| 512 | 53.3 | 41.0 | 1.30 | 35.3 | 1.51 |
| 768 | 77.7 | 59.6 | 1.30 | 50.8 | 1.53 |

Where the time goes (s_memrealtime stamps, hg 64): a 64-key tile takes 1.15-1.3 us, ~0.95 us with the softmax
removed (MFMA ~0.65 us, LDS, one barrier a tile); L2-resident keys are only 4% faster than cold 1 GiB pools. A row's
fixed cost: the cold chain indptr -> list -> first tile (~5 us) and the epilogue (~2.5 us); a row transition inside a
workgroup (last tile to the next row's first softmax) takes ~5 us.

## Tests
```bash
python3 -m pytest tests/attention/sparse_mla_decode_fp8kv_h64_d512_rot64 -q
python3 benchmarks/attention/sparse_mla_decode_fp8kv_h64_d512_rot64/benchmark_decode.py
```
Served shapes T=16..768, edge key counts, blocks, pitch, SWA-only, peaked / flat scores, padding rows, the three
head-group kernels and the persistent one (`hg`, `wgs`) against `reference.py`, bitwise repeats, graph replay into
NaN-filled outputs, splits, one-term P, the rope -> attention -> wo_a chain, the warm-up. `test_saturation.py`:
saturated q (1-100%), scales 8 / 1000, masked blocks, single key, score jumps between tiles; every kernel, split path.
