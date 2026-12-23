# Indexer key LayerNorm + RoPE + e4m3 page-cache insert, 128 dims, 64-token pages (gfx950)

## What it does
One launch normalizes, rotates and quantizes one token's index key per wave and writes it into the GLM-5.4 index
cache: LayerNorm with `norm_weight` / `norm_bias` (fp32, eps 1e-6), interleaved RoPE over 64 dims at `rot_start`
(0 for GLM-5.4; 64 optional), per-token e4m3 quant with ue8m0 scale floor `1e-4`, then the 16x16 shuffled page layout:
page `[pages, 64, 132]` uint8, first 8192 bytes hold the 64 tokens' 128-dim keys at byte offset
`(slot // 16) * 2048 + (dim // 16) * 256 + (slot % 16) * 16 + dim % 16`, bytes 8192..8447 hold 64 fp32 per-token
scales. `slot_mapping < 0` skips the token. Contract: `reference.py`.

## Entry points
- `indexer_k_norm_rope_insert`: in-place cache insert; returns the cache.
- `supports_indexer_k_norm_rope_insert`: whether the inputs fit (gfx950, contiguous bf16 keys, uint8 page layout,
  page stride >= 8448 and 4-byte aligned, rot_start 0 or 64).

An entry (`amd_kernels.warm_up`): the first call per (table dtype, rot_start) compiles its kernel.

## Performance
One MI355X; one graph of 100 launches with distinct inputs, median of 5 x 10 replays, us per call (fp32 table).

| Tokens | us |
|---|---|
| 64 | 2.01 |
| 192 | 2.05 |
| 768 | 2.38 |

## Tests
```bash
python3 -m pytest tests/indexer/indexer_k_norm_rope_fp8_insert_d128_rot64_p64 -q  # contract, offsets, graph, no late compile
python3 benchmarks/indexer/indexer_k_norm_rope_fp8_insert_d128_rot64_p64/benchmark_insert.py
```
