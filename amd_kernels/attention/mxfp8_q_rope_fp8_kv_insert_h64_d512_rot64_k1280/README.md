# Query projection + RoPE + e4m3 epilogue and KV RoPE + e4m3 insert, 64 heads of 512, rotary 64, K 1280

## What it does

The query side of an MLA decode layer from the norm's MXFP8 rows to the sparse attention's inputs, in one launch:
`q = codes @ W^T` (W [32768, 1280] = 64 heads x 512, E4M3 with E8M0 scales), rounded to bf16, then GPT-J RoPE on dims
448..511 of each head, times the query scale inverse, e4m3 (saturating at +-448); and the KV row's RoPE + e4m3 insert
into the sliding-window cache `[pages, block, 512]` at its slot (slot < 0 skips). The 4-wave MXFP8 GEMM of
`gemm/mxfp8_common` writes e4m3 codes from its LDS transpose. Up to 512 rows (one tile per workgroup) the RoPE columns
are rotated on the transpose's read side and each wave inserts one KV row after its q stores; above, the RoPE columns
(1/8 of the output) go to a bf16 side buffer `[rows, 64, 64]` that each workgroup rotates and quantizes after its last
tile, when it also inserts its share of the KV rows. Inputs: row-major codes `[M, 1280]`, scales in AITER's shuffled
layout `[ceil(M / 32) * 32, 40]` (`norm.rmsnorm_dual_mxfp8(..., scale_shuffled=)`), the weight in the (16, 16)
preshuffle, its scales from `preshuffle_weight_scale`. Contract: `reference.py`. Bytes: bit for bit the bf16 GEMM (the
same 16x16x128 MFMA chain over K) followed by `rope_fp8_kv_insert`, at every row count, NaN padding rows included (a
CUDA graph's rows past the batch: codes 0xFF give the chain's NaN -> -448, 0xFE; the kernel leaves MODE.FP16_OVFL
clear, since with it set the scaled MFMA reads an e4m3 NaN code as zero); repeats are bitwise.

## Entry points

- `mxfp8_q_rope_fp8_kv_insert`: the codes and the cache insert into the caller's tensors (an `amd_kernels.warm_up`
  entry: the first call per cache page size compiles every tile).
- `preshuffle_weight_scale`: the weight's scales in the GEMM's layout (load time).
- `plan`: the tile per row count (one launch).

## Performance

One MI355X, graph replay, weights in 10 cold copies (400 MB), inputs per call, A B B A, median us per call. Served
chain: the bf16 MXFP8 GEMM vLLM runs on the same codes, then `rope_fp8_kv_insert` (`benchmark_chain.py`).

| Rows | 96 | 128 | 192 | 256 | 288 | 384 | 441 | 512 | 666 |
|---|---|---|---|---|---|---|---|---|---|
| entry | 12.45 | 13.04 | 16.52 | 17.31 | 22.47 | 23.14 | 23.48 | 24.18 | 40.46 |
| served | 15.76 | 18.39 | 22.75 | 26.67 | 27.39 | 31.25 | 35.27 | 38.01 | 52.53 |

Prefill steps (launches of more than one round of tiles; 1025-16384 rows walk the tiles row-major, which at 8192 rows
takes 390 -> 317 us), same method, 2 rounds:

| Rows | 1024 | 2048 | 4096 | 8192 | 15744 | 16384 |
|---|---|---|---|---|---|---|
| entry | 49.62 | 90.33 | 168.64 | 331.01 | 638.97 | 661.57 |
| served | 66.67 | 121.35 | 230.78 | 450.83 | 857.77 | 890.91 |

Above one round the RoPE columns go through the side buffer and each workgroup's tail (~50 us at 15744 rows,
bandwidth-bound: issuing the next tile's positions early does not shorten it); applying the RoPE on the read side for
every tile, as a one-round launch does, would remove it but needs ~70 more VGPRs per RoPE quadrant than the
persistent pipeline has free (212 + 256 accumulators of 512).

The code stores are non-temporal. Above 512 rows the RoPE columns and the KV insert after the last tile cost about what
a separate launch for them costs, and save its launch boundary. At 257-512 rows the 256x256 tile computes up to 512
rows.

## Tests

```bash
python3 -m pytest tests/attention/mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 -q
python3 benchmarks/attention/mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280/benchmark_chain.py
```
