# bf16 QKV GEMM + q / k RMS norm + interleaved RoPE + K / V insert, N 1280, K 8192, head dim 128

## What it does
One launch for an Ergo TP8 attention layer's prologue: `qkv = x [M, 8192] @ Wqkv^T` (N 1280 = 8 q + 1 k + 1 v heads
of 128, bf16, fp32 sums, one bf16 rounding), per-head RMS norm of q and k with fp32 weights, interleaved (non-NeoX)
RoPE with an fp32 cos | sin cache on sliding layers (none on global layers), then the K / V insert into the paged
cache: bf16 (sliding) or e4m3 of value / scale (global), any block size of 16-128 and the cache's own strides (vLLM's
`[blocks, block, heads, 2 x 128]` LBHNC page with one KV head: K then V per token). q / k / v also land in `out`
[M, 1280] as vLLM's `fused_qk_norm_rope` leaves them. Slots < 0 and rows past the slot mapping are not inserted.
Weight: `pack_weight` (a load-time permutation). Contract: `reference.py` (q / k / v within one bf16 ulp on >= 99.9%,
cosine >= 0.99999 per head, e4m3 codes within one step, deterministic bits). `kernel.py` documents the tile and the
cross-workgroup hand-off; `norm_rope_insert.py` is the tail alone on a bf16 qkv (for a caller that keeps its GEMM).

## Entry points
- `qkv_norm_rope_insert`: the whole prologue, 1-512 rows (an `amd_kernels.warm_up` entry, modes: sliding / global x
  block size); the tile per row count is `host.CONFIGS`.
- `norm_rope_insert`: the tail in place on a bf16 qkv [M, 1280] (any M).
- `pack_weight`: the weight layout. Family entry: `amd_kernels.attention.bf16_qkv_norm_rope_insert`.

## Performance
One MI355X, graph replay over 39 cold weight copies (> 800 MB, HBM every call), min us per call. Chain = vLLM today:
vLLM's unquantized GEMM + `fused_qk_norm_rope` + `reshape_and_cache_flash`.

| M | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 192 | 224 | 288 |
|---|---|---|---|---|---|---|---|---|---|---|
| sliding: chain | 12.38 | 12.77 | 13.41 | 14.40 | 17.68 | 18.03 | 20.58 | 21.13 | 20.81 | 26.46 |
| sliding: this | 7.57 | 7.90 | 9.30 | 11.30 | 11.35 | 13.05 | 14.07 | 15.91 | 18.10 | 20.78 |
| global: chain | 12.91 | 13.31 | 13.94 | 15.00 | 17.99 | 18.36 | 20.99 | - | 21.16 | 27.42 |
| global: this | 7.62 | 8.16 | 9.51 | 11.50 | 11.34 | 13.52 | 14.51 | - | 18.32 | 21.09 |

## Tests
```bash
python3 -m pytest tests/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128 -q
python3 benchmarks/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128/benchmark_qkv_norm_rope_insert.py [--global]
```
