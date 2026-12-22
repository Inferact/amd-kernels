# Query projection + RoPE + e4m3 epilogue and KV RoPE + e4m3 insert, 64 heads of 512, rotary 64, K 1280

## What it does

The query side of an MLA decode layer from the norm's MXFP8 rows to the sparse attention's inputs, in one launch:
`q = codes @ W^T` (W [32768, 1280] = 64 heads x 512, E4M3 with E8M0 scales), rounded to bf16, then GPT-J RoPE on dims
448..511 of each head, times the query scale inverse, e4m3 (saturating at +-448); and the KV row's RoPE + e4m3 insert
into the sliding-window cache `[pages, block, 512]` at its slot (slot < 0 skips). The 4-wave MXFP8 GEMM of
`gemm/mxfp8_common` writes e4m3 codes from its LDS transpose; the RoPE columns (1/8 of the output) go to a bf16 side
buffer `[rows, 64, 64]` that each workgroup rotates and quantizes after its last tile, when it also inserts its share
of the KV rows. Inputs: row-major codes `[M, 1280]`, scales in AITER's shuffled layout `[ceil(M / 32) * 32, 40]`
(`norm.rmsnorm_dual_mxfp8(..., scale_shuffled=)`), the weight in the (16, 16) preshuffle, its scales from
`preshuffle_weight_scale`. Contract: `reference.py`. Bytes: bit for bit the bf16 GEMM (the same 16x16x128 MFMA chain
over K) followed by `rope_fp8_kv_insert`, at every row count, NaN padding rows included (a CUDA graph's rows past
the batch: codes 0xFF give the chain's NaN -> -448, 0xFE; the kernel leaves MODE.FP16_OVFL clear, since with it set
the scaled MFMA reads an e4m3 NaN code as zero); repeats are bitwise.

## Entry points

- `mxfp8_q_rope_fp8_kv_insert`: the codes and the cache insert into the caller's tensors (an `amd_kernels.warm_up`
  entry: the first call per cache page size compiles every tile).
- `preshuffle_weight_scale`: the weight's scales in the GEMM's layout (load time).
- `plan`: the tile per row count (one launch).

## Performance

One MI355X, graph replay, weights in 10 cold copies (400 MB), inputs per call, A B B A, median us per call. Served
chain: the bf16 MXFP8 GEMM vLLM runs on the same codes, then `rope_fp8_kv_insert` (`benchmark_chain.py`).

| Rows | 64 | 96 | 128 | 192 | 256 | 257 | 288 | 324 | 432 | 512 | 576 | 612 | 666 | 720 | 768 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| entry | 13.99 | 14.54 | 15.87 | 20.05 | 20.94 | 26.94 | 27.21 | 27.53 | 28.55 | 30.00 | 39.73 | 39.97 | 40.54 | 41.89 | 43.65 | 49.37 |
| served | 13.72 | 15.80 | 18.54 | 22.90 | 26.54 | 26.44 | 27.53 | 31.33 | 35.34 | 38.25 | 46.34 | 47.48 | 53.57 | 55.19 | 56.71 | 66.69 |

The code stores are non-temporal; the RoPE columns and the KV insert after the last tile cost about what a separate
launch for them costs here, and save its launch boundary in a decode step. At 257-512 rows the 256x256 tile computes up
to 512 rows.

## Tests

```bash
python3 -m pytest tests/attention/mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 -q
python3 benchmarks/attention/mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280/benchmark_chain.py
```
