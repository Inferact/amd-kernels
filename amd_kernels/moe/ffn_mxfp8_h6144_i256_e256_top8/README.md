# FFN half: attention all-reduce + RMSNorm + router + routed and shared MXFP8 experts + all-reduce, h6144, eight ranks

## What it does
The FFN half of one GLM-5.4 decode layer on each of the eight TP ranks, in one persistent launch (256 workgroups x 512
threads, all resident), 1..16 rows: the ranks' attention partials summed onto the residual stream, RMSNorm, router
(gate GEMM, sigmoid + bias, top 8 of 256), routed and shared experts (MXFP8 1x32, SiLU, I 256 a rank), the ranks' MoE
partials summed onto the stream. `attn_partial`, `residual` and the output are bf16 [S, 6144]; the output is equal on
every rank. The routed experts are read in place in AITER's shuffled layout; the shared expert is a copy in the same
layout and runs as one more expert that every token picks with weight 1.

Numerics and tolerances: `reference.py`. Sums run in a fixed order without atomics, so repeats are equal bit for bit.
The ranks exchange columns through peer memory. Hand-offs are tagged words (step epoch, slot), so nothing is zeroed
between launches. Every wait gives up after 10 s and marks all ranks failed instead of hanging. The workgroup roles are
in the module docstring of `kernel.py`.

All ranks must launch the same slots with the same rows in the same order, one launch at a time on a device.

## Entry points
Callers use `amd_kernels.moe.ffn_launch` (`ffn_launch_common`). This package holds:
- `FfnState`: a rank's scratch, epoch, health words and peer memory (collective, once); `step_begin` once a forward,
  `failed` / `failures` after a step, `close`.
- `FfnWeights`, `shuffle_shared`: one layer's weights; the shared expert in the experts' layout.
- `ffn_launch`: one layer (an `amd_kernels.warm_up` entry: its first call compiles 1..16 rows, then the ranks meet).
- `ffn`: the same launch without the warm-up, for a caller that compiles its own row counts.
- `ffn_routed`: router and experts of one rank only, from normalized rows to the rank's partial.
- `unsupported_reason`: why a device or a layer's weights do not fit.

## Performance
8 x MI355X, FlyDSL 0.5.5, GLM-5.4 layer 40, graph replay of 24 calls over 2 weight copies (1.2 GB each), slowest rank's
median us a call. `separate`: the launches vLLM runs in its place, without the shared expert, which this kernel includes.
It ends with the next layer's RMSNorm; `+ norm` is this kernel and a separate RMSNorm launch, so the same outputs.

| rows | separate us | this kernel us | speedup | + norm us | speedup |
|---|---|---|---|---|---|
| 1 | 60.8 | 33.7 | 1.80x | 35.8 | 1.70x |
| 2 | 67.7 | 38.2 | 1.77x | 40.4 | 1.68x |
| 4 | 75.9 | 47.2 | 1.61x | 49.3 | 1.54x |
| 8 | 90.1 | 68.5 | 1.32x | 71.0 | 1.27x |
| 12 | 117.8 | 90.4 | 1.30x | 92.6 | 1.27x |
| 16 | 127.4 | 104.2 | 1.22x | 106.7 | 1.19x |

## Tests
```bash
python3 -m pytest tests/moe/ffn_mxfp8_h6144_i256_e256_top8 -q   # test_ffn_ranks8: 8 GPUs
python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py   # 8 GPUs
```
`FFN_CHECKPOINT` / `FFN_RANK_CHECKPOINT`: checkpoint weights in place of random ones (the tests' docstrings).
