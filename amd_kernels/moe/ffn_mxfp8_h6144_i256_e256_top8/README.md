# FFN half: attention all-reduce + RMSNorm + router + routed and shared MXFP8 experts + all-reduce, h6144, eight ranks

## What it does
The FFN half of one GLM-5.4 decode layer on each of the eight TP ranks, in one persistent launch (256 workgroups x 512
threads, all resident), 1..16 rows: the ranks' attention partials summed onto the residual stream, RMSNorm, router (gate
GEMM, sigmoid + bias, top 8 of 256), routed and shared experts (MXFP8 1x32, SwiGLU without a clamp, I 256 a rank), the
ranks' MoE partials summed onto the stream. `attn_partial`, `residual` and the output are bf16 [S, 6144]; the output is
equal on every rank, and `residual` must be. The routed experts are read in place in AITER's shuffled layout; the shared
expert is a copy in the same layout and runs as one more expert that every token picks with weight 1.

Numerics and tolerances: `reference.py`. Sums run in a fixed order without atomics, so repeats are equal bit for bit.
The ranks exchange columns through peer memory: below 12 rows every rank sends its whole partial to every rank; from
12 rows it sends each 128-column slice to one owner rank, which adds the slice and sends the result to every rank.
Hand-offs are tagged words (step epoch, slot), so nothing is zeroed between launches. Every wait gives up after 10 s
and marks all ranks failed instead of hanging: rank 0's `flags` before any affected value is sent, the other ranks'
`health` word by the end of the launch. A device-side check on rank 0 must read both (`failed` does). The workgroup
roles are in the module docstring of `kernel.py`.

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
8 x MI355X, FlyDSL 0.5.5, random weights in GLM-5.4's shapes, graph replay of 24 calls over 2 weight copies (1.2 GB
each), slowest rank's median us a call, mean of two runs (within 0.5 us of each other).

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| us | 29.9 | 33.2 | 38.2 | 42.5 | 52.8 | 57.9 | 62.1 | 65.7 | 69.2 | 73.8 | 79.2 | 84.3 | 85.8 | 87.5 | 90.1 | 91.8 |

## Tests
```bash
python3 -m pytest tests/moe/ffn_mxfp8_h6144_i256_e256_top8 -q   # test_ffn_ranks8: 8 GPUs
python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py $(seq 1 16)   # 8 GPUs
```
