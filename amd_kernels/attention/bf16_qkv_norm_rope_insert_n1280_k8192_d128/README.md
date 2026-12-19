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
  block size); the tile per row count is `host.CONFIGS`; launches that share a workspace (one per device and stream; a
  graph uses its capture stream's) must not overlap (`host._workspace`).
- `norm_rope_insert`: the tail in place on a bf16 qkv [M, 1280] (any M).
- `pack_weight`: the weight layout. Family entry: `amd_kernels.attention.bf16_qkv_norm_rope_insert`.

## Performance
One MI355X, graph replay over 39 cold weight copies (> 800 MB, HBM every call), min us per call. Chain = vLLM today:
vLLM's unquantized GEMM + `fused_qk_norm_rope` + `reshape_and_cache_flash`.

| M | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 192 | 224 | 288 | 336 | 384 | 432 | 448 | 480 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sliding: chain | 15.70 | 12.81 | 13.33 | 14.55 | 17.59 | 18.03 | 20.67 | 21.05 | 20.87 | 26.53 | 26.02 | 26.67 | 29.41 | 29.50 | 30.00 | 31.24 |
| sliding: this | 7.54 | 7.89 | 9.26 | 11.29 | 11.39 | 13.03 | 13.98 | 15.88 | 15.37 | 17.04 | 18.62 | 20.39 | 22.81 | 22.95 | 24.54 | 27.01 |
| global: chain | 16.35 | 13.33 | 13.95 | 15.15 | 17.99 | 18.41 | 20.96 | 21.47 | 21.24 | 27.32 | 27.06 | 27.53 | 29.92 | 30.19 | 30.68 | 31.79 |
| global: this | 7.57 | 8.11 | 9.40 | 11.53 | 11.40 | 13.44 | 14.69 | 16.40 | 15.56 | 17.21 | 18.79 | 20.41 | 23.05 | 23.11 | 25.27 | 27.54 |

## Tests
```bash
python3 -m pytest tests/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128 -q
python3 benchmarks/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128/benchmark_qkv_norm_rope_insert.py [--global]
```
