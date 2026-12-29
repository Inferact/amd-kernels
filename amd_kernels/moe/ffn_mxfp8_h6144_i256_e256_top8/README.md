# FFN half: attention all-reduce + RMSNorm + router + routed and shared MXFP8 experts + all-reduce, h6144, eight ranks

## What it does
The FFN half of one GLM-5.4 decode layer on each of the eight TP ranks, in one persistent launch (256 workgroups x 512
threads, all resident), 1..16 rows: the ranks' attention partials summed onto the residual stream, RMSNorm, router (gate
GEMM, sigmoid + bias, top 8 of 256), routed and shared experts (MXFP8 1x32, SwiGLU without a clamp, I 256 a rank), the
ranks' MoE partials summed onto the stream. `attn_partial`, `residual` and the output are bf16 [S, 6144]; the output is
equal on every rank. The routed experts are read in place in AITER's shuffled layout; the shared expert is a copy in the
same layout and runs as one more expert that every token picks with weight 1.

Numerics and tolerances: `reference.py`. Sums run in a fixed order without atomics, so repeats are equal bit for bit.
The ranks exchange columns through peer memory: below 12 rows every rank sends its whole partial to every rank; from 12
rows it sends each 128-column slice to one owner rank, which adds the slice and sends the result to every rank. Hand-offs are tagged words (step epoch, slot), so nothing is zeroed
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
8 x MI355X, FlyDSL 0.5.5, AITER 0.1.29.post1 + ROCm/aiter#8550 and #7622, random weights in GLM-5.4's shapes, graph
replay of 24 calls over 2 weight copies (1.2 GB each), slowest rank's median us a call. `separate`: the launches vLLM
runs in its place, without the shared expert, which this kernel includes. It ends with the next layer's RMSNorm;
`+ norm` is this kernel and a separate RMSNorm launch, so the same outputs.

| rows | separate us | this kernel us | speedup | + norm us | speedup |
|---|---|---|---|---|---|
| 1 | 60.1 | 33.7 | 1.78x | 35.7 | 1.68x |
| 2 | 66.9 | 37.6 | 1.78x | 39.8 | 1.68x |
| 3 | 70.7 | 44.2 | 1.60x | 46.3 | 1.53x |
| 4 | 75.6 | 46.9 | 1.61x | 48.9 | 1.55x |
| 5 | 79.3 | 56.3 | 1.41x | 58.6 | 1.35x |
| 6 | 83.0 | 60.9 | 1.36x | 63.5 | 1.31x |
| 7 | 87.5 | 64.2 | 1.36x | 66.6 | 1.31x |
| 8 | 89.5 | 68.0 | 1.32x | 70.5 | 1.27x |
| 9 | 93.4 | 72.2 | 1.29x | 74.6 | 1.25x |
| 10 | 100.1 | 76.2 | 1.31x | 78.7 | 1.27x |
| 11 | 106.8 | 81.8 | 1.31x | 84.2 | 1.27x |
| 12 | 113.8 | 88.6 | 1.28x | 90.8 | 1.25x |
| 13 | 117.2 | 91.7 | 1.28x | 94.0 | 1.25x |
| 14 | 120.2 | 94.7 | 1.27x | 97.2 | 1.24x |
| 15 | 121.7 | 97.5 | 1.25x | 99.9 | 1.22x |
| 16 | 124.0 | 100.3 | 1.24x | 102.9 | 1.21x |

## Tests
```bash
python3 -m pytest tests/moe/ffn_mxfp8_h6144_i256_e256_top8 -q   # test_ffn_ranks8: 8 GPUs
python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py $(seq 1 16)   # 8 GPUs
```
