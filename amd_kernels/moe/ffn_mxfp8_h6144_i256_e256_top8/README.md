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
`health` word by the end of the launch. A device-side check on rank 0 must read both (`failed` does). The workgroup roles are in the module docstring of `kernel.py`.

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
replay of 24 calls over 2 weight copies (1.2 GB each), slowest rank's median us a call, mean of two runs (within 0.5 us
of each other for this kernel). `separate`: the launches vLLM runs in its place, without the shared expert, which this
kernel includes. It ends with the next layer's RMSNorm; `+ norm` is this kernel and a separate RMSNorm launch, so the
same outputs.

| rows | separate us | this kernel us | speedup | + norm us | speedup |
|---|---|---|---|---|---|
| 1 | 60.9 | 29.9 | 2.04x | 31.8 | 1.92x |
| 2 | 67.5 | 33.2 | 2.04x | 35.3 | 1.92x |
| 3 | 70.6 | 38.2 | 1.85x | 40.3 | 1.75x |
| 4 | 75.4 | 42.5 | 1.77x | 44.8 | 1.68x |
| 5 | 79.5 | 52.8 | 1.50x | 55.0 | 1.44x |
| 6 | 83.2 | 57.9 | 1.44x | 60.2 | 1.38x |
| 7 | 87.6 | 62.1 | 1.41x | 64.5 | 1.36x |
| 8 | 89.4 | 65.7 | 1.36x | 68.2 | 1.31x |
| 9 | 93.5 | 69.2 | 1.35x | 71.7 | 1.30x |
| 10 | 100.2 | 73.8 | 1.36x | 76.4 | 1.31x |
| 11 | 107.2 | 79.2 | 1.35x | 81.8 | 1.31x |
| 12 | 114.0 | 84.3 | 1.35x | 86.9 | 1.31x |
| 13 | 117.5 | 85.8 | 1.37x | 88.5 | 1.33x |
| 14 | 120.5 | 87.5 | 1.38x | 90.3 | 1.33x |
| 15 | 122.3 | 90.1 | 1.36x | 92.8 | 1.32x |
| 16 | 124.4 | 91.8 | 1.35x | 94.4 | 1.32x |

## Tests
```bash
python3 -m pytest tests/moe/ffn_mxfp8_h6144_i256_e256_top8 -q   # test_ffn_ranks8: 8 GPUs
python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py $(seq 1 16)   # 8 GPUs
```
