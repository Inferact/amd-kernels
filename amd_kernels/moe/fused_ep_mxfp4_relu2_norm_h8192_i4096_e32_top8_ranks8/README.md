# Fused expert-parallel ReLU² MoE with per-expert output RMSNorm, H8192 I4096 top8, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of Amazon Ergo (256 experts over 8 ranks, `epr` = 32 local experts by
default; any `epr` <= 63 is a shape parameter, 32 and 33 are tested): MXFP8 quantize of bf16 rows (or MXFP8 rows as
given), dispatch to the owner ranks, gate-only GEMM1 with `relu(g)^2` and MXFP8 requant in the epilogue, GEMM2, and a
return of each unweighted bf16 route row to the token's rank as its tile finishes (8-rank pools that can push hold 256
MiB of staging rows for movers, see `ExpertParallel`). The combine on the token's rank normalizes each slot with its
expert's scale (`bf16(y * rsqrt(mean(y^2) + eps) * scale[e])`), weights it and sums a token's 8 slots in slot order
(fp32, one rounding). Out: bf16 `[rows, 8192]`. Weights MXFP4 in AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4`
layouts with `gate_up=False`, or w2's codes in the row layout of `moe/mxfp4_relu2_norm_h8192_i4096_e32_top8`
(`ExpertWeights.w2_rows`, same output bits); `norm_scale` is the `[epr * world, 8192]` FP32 table of every rank's
experts. No output atomics, bitwise repeatable, graph capturable. Per-rank row counts may differ (0 = idle rank ..
1024); `topk_ids` are physical rank-major ids (-1 pads contribute zero). Contract: `reference.py` over all ranks
(cosine >= 0.99999, each row >= 0.9999). Protocol and assumptions as `moe/fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8`:
one `epr` for all ranks, one node, one call in flight per device, every rank calls every layer.

## Entry points

- `ExpertWeights.from_row_major` / `ExpertWeights.from_shuffled`: one layer's local experts in the kernel layouts
  (once, before graph capture), or views of tensors already in them.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer); calling it runs the layer on the rank's bf16 or MXFP8 rows.
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).
- `ExpertParallel.shared_up_weights` and the call's `shared_up`: on 8 ranks the workgroups that wait for the ranks' rows also
  compute a shared expert's `relu(x @ W.T)^2` (8192 -> 8192, MXFP8 in, weights and out) on the rank's own bf16 rows;
  `serves_shared_up(rows)` says where that is faster than launches of its own (256 to 1024 tokens a rank).

`host.DISPATCH` / `host.sized_tokens` pick the tile tier by token count; `rows_hint` sizes the tiles for a larger
count (a rank idle in this call still receives the busy ranks' routes: serving passes the mean count over the ranks).

## Performance

8 x MI355X, graph replay of 20 distinct inputs, us per call (max over ranks), best of 2 runs; zipf =
Zipf 1.2 expert popularity. Staged = what a DP + EP deployment runs without it (vLLM's all-gather / reduce-scatter
EP): RCCL all-gather of the bf16 rows, ids and weights, the single-rank `moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` on
every gathered token, RCCL reduce-scatter.

| T per rank | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| fused uniform | 86 | 189 | 196 | 201 | 234 | 253 | 322 | 494 | 844 |
| fused zipf | 66 | 154 | 167 | 223 | 251 | 349 | 489 | 842 | 1618 |
| staged uniform | 118 | 230 | 258 | 291 | 339 | 389 | 716 | 1370 | 2669 |
| staged zipf | 102 | 184 | 260 | 353 | 344 | 443 | 828 | 1591 | 3157 |

1.19-3.16x. From T 32 every local expert is read once per call (1 GB per rank); from T 256 the return of unreduced
route rows (T 1024: 134 MB per rank) over xGMI binds.

`w2_rows` (w2 in the row layout; the same weights in both layouts, A B B A in one process, two runs, uniform and zipf):
+0.3..+0.5% a call at T 1024, +0.4..+4.5% at 512, +0.7..+1.6% at 384, +1.2..+2.3% at 138, +1.5..+1.6% at 36 with
`rows_hint` 180 (the bm-32 / 512-workgroup tier); run-to-run spread up to ~1%.

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_experts.py
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_experts.py --baseline
PYTHONPATH=. torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/sweep_dispatch.py
```

Needs 8 GPUs (one process per GPU through `tests/multi_gpu8.py`); the package's tests take ~13 min.
