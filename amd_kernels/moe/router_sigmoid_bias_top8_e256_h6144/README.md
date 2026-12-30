# MoE decode routing of a rank that holds all 256 experts, H 6144: gate, top-8, expert sort, MXFP8 rows

## What it does
Everything the routed MXFP8 experts of a tensor-parallel rank (GLM-5.4) take, in one launch from `x bf16 [n, 6144]`
(n <= 64), the bf16 gate `W [256, 6144]` (load-time `shuffle_weight` layout) and the fp32 correction bias:
- the fp32 logits, `s = sigmoid(logit)`, the 8 largest `s + bias` (equal choices by lower id), weights
  `s * (scale / sum)`: `topk_weights` fp32, `topk_ids` int32 `[n, 8]`;
- the sort by expert in 16- or 32-row blocks (`ids` token | slot << 24, `weights`, `block_experts`, `num_valid`);
- the rows in MXFP8 (e4m3 codes, e8m0 per 32 columns), row-major and with the scales in the sorted rows' 32-row tiles;
- the zeroed bf16 buffer the experts accumulate into (optional).

`sort=False` returns only the top-8 and the row-major MXFP8 rows, for an expert-parallel launch that dispatches the rows
by the ids itself (GLM-5.4 DP8 x EP8). Same ids, weights, codes and scales as with the sort; `expert_offset` has no
effect.

Contract: `reference.py` (ids equal outside choices within 1e-5, weights to 2e-6 relative; sort and MXFP8 bit for bit).
Deterministic, no atomics into outputs, CUDA-graph safe, one call at a time per device (the workspace).

The split-K GEMM, its parity-tagged hand-off and the top-8 are `router_sigmoid_bias_top8_e256_h8192`'s decode launch;
this package's sort takes every expert (no `expert_offset`) and also writes the sorted scales and the zeroed buffer.

## Entry points
- `router_sigmoid_bias_top8_e256_h6144`: the routing (an `amd_kernels.warm_up` entry: the first call compiles every row
  tier); `make_routing`: its output buffers for one n (graph capture).
- `shuffle_weight`, `shuffle_weight_` (in place), `unshuffle_weight`: the gate's load-time layout.
- Callers use `amd_kernels.moe.expert_routing` / `prepare_expert_routing`; the dispatch is in `expert_routing_common`.

## Performance
MI355X, FlyDSL 0.5.5, standalone graph replay, 106 cold gate copies, random gate and rows; median us a call.

| n | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| us | 8.0 | 8.2 | 8.4 | 9.3 | 9.8 | 10.1 | 10.5 | 10.9 | 12.2 | 13.2 |
| us, `sort=False` | 5.7 | 5.7 | 5.7 | 5.8 | 5.8 | 5.8 | 6.0 | 6.0 | 6.2 | 6.5 |

## Tests
```bash
python3 -m pytest tests/moe/router_sigmoid_bias_top8_e256_h6144 -q
python3 benchmarks/moe/router_sigmoid_bias_top8_e256_h6144/benchmark_router.py [--no-sort] [n ...]
```
