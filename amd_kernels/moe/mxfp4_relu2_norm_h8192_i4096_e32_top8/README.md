# MXFP8 x MXFP4 ReLU² routed experts with per-expert output RMSNorm, H8192 I4096 E32 top8 (gfx950)

## What it does

One expert-parallel rank's routed experts of a 256-expert top-8 MoE whose experts are gate-only ReLU² and whose every
expert output gets an RMSNorm with that expert's scale before the weighted top-k sum (Amazon Ergo): 32 local experts
(the count is the weights' first dimension, up to 64), hidden 8192, intermediate 4096, FlyDSL only. Weights MXFP4
(e2m1 + e8m0 per 32 K) in the layouts of AITER's `shuffle_weight_a16w4` / `shuffle_scale_a16w4` with `gate_up=False`
(the MXFP4 MoE weights a serving stack already shuffled for AITER serve as they are); activations MXFP8 (e4m3 + e8m0 per 32) or bf16 (quantized in the
routing launch). Per route: GEMM1 on the scaled FP4 x FP8 MFMA (fp32), `relu(g)^2` in fp32, requantized to MXFP8 in
the GEMM1 epilogue, GEMM2, one bf16 rounding. The combine normalizes each slot over its row with its expert's scale
(`bf16(y * rsqrt(mean(y^2) + eps) * scale)`), weights it and sums a token's 8 slots in slot order (fp32, one
rounding). No output atomics: runs are bitwise repeatable, graph replay equals eager. Contract: `reference.py`
(cosine >= 0.99999).

In: the router's `topk_ids` as local ids (an id outside [0, E), such as -1 or another rank's expert, contributes
zero), FP32 `topk_weights`, FP32 `norm_scale [E, 8192]`. Out: bf16 `[n, 8192]`, or with `return_slots` the
unnormalized slots.

## Entry points

- `ExpertWeights.from_row_major` / `ExpertWeights.from_shuffled`: the checkpoint tensors in the kernel layouts once,
  or views of tensors already in them.
- `mxfp4_experts`: the experts of `n <= 32768` tokens (fused launch for `n <= 1024`, separate prefill launches chunked
  under the 2 GiB slot buffer limit above); a `warm_up` entry per mode (bf16 or MXFP8, slots or combined, local expert
  count).
- `kernel.compile_experts` / `host.DISPATCH`: GEMM1, GEMM2 and the normalizing combine in one launch after the sort
  launch; the token count -> tile table. One call at a time per device (`host.ready_counters`).

## Performance

One MI350X, one TP8 + EP8 rank (256 experts, 32 local, so about one route in eight is local), bf16 tokens, graph
replay, median us per call; skewed: odds ~ 1 / (rank + 1) over the 256 experts.

| T tokens | 1 | 8 | 16 | 64 | 128 | 256 | 448 | 576 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 31.7 | 58.4 | 78.2 | 182.2 | 198.9 | 211.4 | 231.2 | 246.7 | 292.0 |
| skewed | 14.0 | 44.8 | 50.0 | 133.4 | 172.5 | 245.8 | 224.4 | 248.8 | 288.7 |

Limit: the HBM weight stream (35.6 MB per expert); from T 64 most of the 32 local experts are read once per call
(T 64 uniform: about 28 experts in 182 us, 5.5 TB/s; T 1024: all 32 in 292 us, 3.9 TB/s as the MFMA work grows).

## Tests

```bash
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/benchmark_experts.py
python3 benchmarks/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8/sweep_dispatch.py
```
