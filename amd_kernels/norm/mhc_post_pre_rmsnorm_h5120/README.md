# mHC seam: post-mix + gates + collapse + RMSNorm (+ MXFP8), hidden 5120

## What it does

One launch per mHC seam (four residual streams, hidden 5120): the post-mix of the previous sub-layer's output, the gate
projection `flatten(R') @ fn^T` (`fn` fp32 `[24, 20480]`), the pre / post / Sinkhorn comb gates, the collapse with the
carried pre gate, and the RMSNorm of the collapse. `reference.py` is the contract (formulas, bf16 rounding points,
tolerance); AITER's HIP `mega_mhc` agrees with it to cosine >= 0.9999997 on every output. The projection multiplies bf16
`R'` by `fn` split into bf16 hi + lo (`pack_gate_weight`, once at load time), fp32 accumulation; reductions have a fixed
order, so repeated calls are bitwise identical. Rows m <= 4096 (tuned at 16 ... 768). No post-mix (`sublayer_out`
absent) and no carried gate (`pre_mix` absent: stream 0) are variants. With a carried gate above 288 rows
`kernel_coalesced.py` serves (whole rows per wave); against `kernel.py` its new residual and MXFP8 scales are bitwise,
the gates within 3e-6 and the layer input within one bf16 ulp (another summation order of the rstd).

Outputs: new residual bf16, `post [m,4,1]`, `comb [m,4,4]`, `next_pre [m,4]` (fp32, the next seam's gates) and the
normed bf16 `layer_input`. `quant=True` adds, in the same launch, MXFP8 codes e4m3 `[m,5120]` and row-major E8M0
bytes `[m,160]` of `layer_input` (`ceil(log2(amax/448))` per 32 columns, the contract of
`norm/rmsnorm_dual_mxfp8_q1280_kv512`). `aux_mean=True` adds the mean of the four new streams (bf16 `[m,5120]`).
Producers and consumers. Attention seam (attn_norm weight): bf16 `layer_input` feeds the bf16 skinny GEMMs
(compressor kv_score, indexer weights_proj); codes + scales feed the fused wq_a + wkv MXFP8 GEMM. FFN seam (ffn_norm
weight): bf16 `layer_input` feeds the router (needs bf16); codes + scales feed the shared-expert gate_up and the
routed MXFP8 experts. `aux_mean` on the seam after layers 37 / 38 yields the draft's auxiliary hidden states with no
standalone post + mean launches (the last one comes from `norm/mhc_post_collapse_rmsnorm_h5120`).

## Entry points

- `mhc_post_pre_rmsnorm`: the seam; calls share one scratch per device and run serially, CUDA-graph safe after one
  call (or the warm-up) outside capture.
- `pack_gate_weight`: `fn` -> the kernel's B operands, once per layer weight.
- `warmup_mhc_post_pre_rmsnorm`: compiles every variant.

Dispatch: `host._coalesced_config` (carried gate, above 288 rows) and `host._config` pick the kernel and its (splits,
waves) by row count.

## Performance

One MI355X, shared with other jobs. Graphs of 100 distinct inputs, five replays, rounds A B B A, median us. Baseline:
AITER `mega_mhc` (one HIP launch; `mxfp8` is its fused MXFP8 mode; `+aux` adds `mhc_post` and `mean` launches; no-post:
`mxfp8` without the post-mix).

| rows | bf16 HIP | bf16 here | MXFP8 HIP | MXFP8 here | +aux HIP | +aux here | no-post HIP | no-post here |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 7.87 | 8.38 | 7.85 | 8.82 | 14.06 | 8.99 | 7.81 | 6.97 |
| 64 | 8.71 | 9.09 | 8.73 | 9.53 | 16.74 | 10.14 | 8.21 | 7.61 |
| 128 | 10.06 | 9.26 | 10.14 | 9.71 | 19.50 | 10.30 | 8.51 | 8.18 |
| 256 | 11.13 | 12.31 | 11.67 | 12.34 | 23.12 | 12.76 | 9.39 | 9.66 |
| 336 | 15.00 | 13.40 | 15.37 | 13.67 | 28.62 | 14.66 | 11.52 | 10.52 |
| 384 | 15.52 | 13.66 | 15.87 | 13.94 | 30.30 | 14.98 | 11.85 | 10.75 |
| 432 | 18.24 | 19.16 | 18.70 | 19.73 | 34.01 | 20.96 | 13.12 | 14.56 |
| 512 | 18.76 | 19.33 | 19.16 | 19.95 | 35.88 | 21.06 | 13.49 | 14.95 |
| 612 | 24.27 | 19.93 | 24.72 | 20.59 | 43.52 | 21.57 | 16.81 | 15.42 |
| 720 | 24.99 | 20.66 | 25.35 | 21.25 | 47.07 | 22.31 | 17.14 | 16.79 |
| 768 | 25.17 | 20.76 | 25.93 | 21.37 | 47.88 | 22.50 | 17.23 | 16.93 |

Above 288 rows (`kernel_coalesced.py`) faster at 336-384 and 612-768 rows (9-19 % with the MXFP8 output), slower at
432-512 (3-5 %); +aux is faster at every size (the baseline needs two more launches). HBM floor at 8 TB/s: 0.2 us at 16
rows, 9.8 us at 768 (79 MB); graph-node floor about 2.6 us.

## Tests

```bash
python3 -m pytest tests/norm/mhc_post_pre_rmsnorm_h5120 -q
python3 benchmarks/norm/mhc_post_pre_rmsnorm_h5120/benchmark_seam.py
```

Rows 1 ... 4096 (every dispatch bucket and a partial block), the variants against `reference.py` (per-row cosine
>= 0.99999, MXFP8 codes and bytes exact against the bf16 output), repeat bitwise, `kernel_coalesced.py` against
`kernel.py`, zero rows, poisoned graph outputs with changed inputs, warm-up coverage (no compile afterwards), dispatch
bounds.
