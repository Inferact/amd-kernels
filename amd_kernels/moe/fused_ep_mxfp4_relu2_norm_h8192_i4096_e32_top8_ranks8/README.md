# Fused expert-parallel ReLU² MoE with per-expert output RMSNorm, H8192 I4096 top8, 8 ranks (gfx950)

## What it does

One launch per rank for a whole EP MoE layer of Amazon Ergo (256 experts over 8 ranks, `epr` = 32 local experts by
default; any `epr` <= 63 is a shape parameter, 32 and 33 are tested): MXFP8 quantize of bf16 rows (or MXFP8 rows as
given), dispatch to the owner ranks, gate-only GEMM1 with `relu(g)^2` and MXFP8 requant in the epilogue, GEMM2, and a
return of each unweighted bf16 route row to the token's rank as its tile finishes. The combine on the token's rank
normalizes each slot with its expert's scale (`bf16(y * rsqrt(mean(y^2) + eps) * scale[e])`), weights it and sums a
token's 8 slots in slot order (fp32, one rounding). Out: bf16 `[rows, 8192]`. Weights MXFP4 in AITER's
`shuffle_weight_a16w4` / `shuffle_scale_a16w4` layouts with `gate_up=False`, or w2's codes in the row layout of
`moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` (`ExpertWeights.w2_rows`, same output bits); `norm_scale` is the
`[epr * world, 8192]` FP32 table of every rank's experts. No output atomics, bitwise repeatable, graph capturable.
Ranks can have different row counts, including zero. Each token's valid physical expert IDs are distinct and
rank-major. Padding IDs (-1) contribute zero. The `reference.py` contract is cosine >= 0.99999 overall and >= 0.9999
per nonzero row. Use the same capacity and expert count on all ranks on one node. Each rank calls every layer,
with one call in flight per device.

## Entry points

- `ExpertWeights.from_row_major` / `ExpertWeights.from_shuffled`: one layer's local experts in the kernel layouts
  (once, before graph capture), or views of tensors already in them.
- `ExpertParallel`: one rank's IPC pool, control words and scratch (a collective, created before capture, one per
  process for every layer). Capacity defaults to 1,024 rows per rank. With 8 ranks and 32 experts each,
  `max_tokens=2048` selects a 2,048-row pool on every rank (+463 MiB per rank including scratch).
- `ExpertParallel.warm_up`: compiles every token-count tier (a collective, before capture).

`host.DISPATCH` / `host.sized_tokens` pick the tile tier by token count; `rows_hint` sizes the tiles for a larger
count (a rank idle in this call still receives the busy ranks' routes: serving passes the mean count over the ranks).

## Performance

8 x MI355X, graph replay of 20 distinct inputs, us per call (max over ranks), best of 2 runs; zipf =
Zipf 1.2 expert popularity. Staged = what a DP + EP deployment runs without it (vLLM's all-gather / reduce-scatter
EP): RCCL all-gather of the bf16 rows, ids and weights, the single-rank `moe/mxfp4_relu2_norm_h8192_i4096_e32_top8` on
every gathered token, RCCL reduce-scatter.

| T per rank | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| fused uniform | 87 | 188 | 196 | 200 | 231 | 254 | 332 | 538 | 974 |
| fused zipf | 66 | 154 | 167 | 224 | 252 | 363 | 575 | 998 | 1888 |
| staged uniform | 118 | 230 | 258 | 291 | 339 | 389 | 716 | 1370 | 2669 |
| staged zipf | 102 | 184 | 260 | 353 | 344 | 443 | 828 | 1591 | 3157 |

1.19-2.74x. From T 32 every local expert is read once per call (1 GB per rank); from T 256 the return of unreduced
route rows (T 1024: 134 MB per rank) over xGMI binds.

`w2_rows` (w2 in the row layout; the same weights in both layouts, two A B B A rounds in one process, two runs, uniform
and zipf): -0.2..+1.0% a call at T 1024, +0.3..+1.1% at 384, +0.2..+2.1% at 138, +0.4..+0.7% at 36 with `rows_hint` 180
(the bm-32 / 512-workgroup tier).

## Tests

```bash
python3 -m pytest tests/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 -q
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_experts.py
torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_experts.py --baseline
PYTHONPATH=. torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/benchmark_prefill.py
PYTHONPATH=. torchrun --nproc-per-node 8 benchmarks/moe/fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8/sweep_dispatch.py
```
