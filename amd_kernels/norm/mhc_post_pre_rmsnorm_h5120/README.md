# mHC seam: post-mix + gates + collapse + RMSNorm (+ MXFP8), hidden 5120

## What it does

One launch per mHC seam (four residual streams, hidden 5120): the post-mix of the previous sub-layer's output, the gate
projection `flatten(R') @ fn^T` (`fn` fp32 `[24, 20480]`), the pre / post / Sinkhorn comb gates, the collapse with the
carried pre gate, and the RMSNorm of the collapse. `reference.py` is the contract (formulas, bf16 rounding points,
tolerance). The projection multiplies bf16 `R'` by `fn` split into bf16 hi + lo (`pack_gate_weight`, once at load
time), fp32 accumulation; reductions have a fixed order, so repeated calls are bitwise identical. Rows m <= 4096 (tuned
at 16 ... 768). No post-mix (`sublayer_out` absent) and no carried gate (`pre_mix` absent: stream 0) are variants. With
a carried gate above 288 rows `kernel_coalesced.py` serves (whole rows per wave); against `kernel.py` its new residual
and MXFP8 scales are bitwise, the gates within 3e-6 and the layer input within one bf16 ulp (another rstd sum order).

Outputs: new residual bf16, `post [m,4,1]`, `comb [m,4,4]`, `next_pre [m,4]` (fp32, the next seam's gates) and the
normed bf16 `layer_input`. `quant=True` adds, in the same launch, MXFP8 codes e4m3 `[m,5120]` and row-major E8M0
bytes `[m,160]` of `layer_input` (`ceil(log2(amax/448))` per 32 columns, the contract of
`norm/rmsnorm_dual_mxfp8_q1280_kv512`). `aux_mean=True` adds the mean of the four new streams (bf16 `[m,5120]`).
Consumers: the attention seam's bf16 `layer_input` feeds the bf16 skinny GEMMs, its codes the fused wq_a + wkv GEMM;
the FFN seam's feed the router and the MXFP8 experts. `aux_mean` after layers 37 / 38: the draft's auxiliary states.

## Entry points

- `mhc_post_pre_rmsnorm`: the seam; calls share one scratch per device and run serially, CUDA-graph safe after one
  call (or the warm-up) outside capture.
- `pack_gate_weight`: `fn` -> the kernel's B operands, once per layer weight.
- `warmup_mhc_post_pre_rmsnorm`: compiles every variant.

Dispatch: `host._coalesced_config` (carried gate, above 288 rows), else `host._config`: kernel, splits, waves.

## Performance

One MI355X, shared with other jobs. Graphs of 100 distinct inputs, five replays, rounds A B B A, median us. `served`:
the seam the caller runs otherwise, one HIP launch (`+aux` adds post-mix and mean launches; no-post: MXFP8 output).

| rows | bf16 served | bf16 here | MXFP8 served | MXFP8 here | +aux served | +aux here | no-post served | no-post here |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 7.80 | 8.58 | 7.76 | 8.98 | 13.99 | 9.14 | 7.66 | 7.08 |
| 128 | 10.14 | 9.21 | 10.21 | 9.65 | 19.68 | 10.21 | 8.62 | 8.10 |
| 256 | 11.23 | 12.25 | 11.75 | 12.34 | 23.26 | 12.69 | 9.38 | 9.67 |
| 336 | 15.47 | 13.27 | 15.73 | 13.52 | 28.70 | 14.61 | 11.70 | 10.31 |
| 384 | 15.66 | 13.70 | 15.98 | 13.96 | 30.44 | 14.98 | 11.88 | 10.77 |
| 432 | 18.45 | 17.74 | 18.91 | 18.16 | 34.37 | 19.77 | 13.29 | 13.41 |
| 512 | 18.93 | 18.50 | 19.34 | 18.97 | 36.02 | 20.40 | 13.60 | 14.23 |
| 612 | 24.34 | 19.27 | 24.98 | 19.77 | 43.55 | 20.96 | 16.75 | 14.85 |
| 720 | 25.27 | 20.55 | 25.91 | 20.98 | 47.34 | 22.04 | 17.10 | 16.02 |
| 768 | 25.47 | 20.90 | 26.15 | 21.30 | 48.36 | 22.55 | 17.18 | 16.52 |

Above 288 rows (`kernel_coalesced.py`) faster than the served seam with the MXFP8 output at every row count (2-21 %);
+aux faster at every size. HBM floor at 8 TB/s: 9.8 us at 768 rows.

## Tests

```bash
python3 -m pytest tests/norm/mhc_post_pre_rmsnorm_h5120 -q
python3 benchmarks/norm/mhc_post_pre_rmsnorm_h5120/benchmark_seam.py
```

Rows 1 ... 4096, every variant against `reference.py`, bitwise repeats, `kernel_coalesced.py` against `kernel.py`,
zero rows, graph replay with changed inputs, warm-up coverage, dispatch bounds.
