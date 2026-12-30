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
replay of 24 calls over 2 weight copies (1.2 GB each), slowest rank's median us a call, mean of two runs (at 12 rows
this kernel took 88.5 and 85.9 us; elsewhere the two are within 0.8 us). `separate`: the launches vLLM runs in its
place, without the shared expert, which this kernel includes. It ends with the next layer's RMSNorm; `+ norm` is this
kernel and a separate RMSNorm launch, so the same outputs.

| rows | separate us | this kernel us | speedup | + norm us | speedup |
|---|---|---|---|---|---|
| 1 | 59.9 | 33.9 | 1.77x | 36.1 | 1.66x |
| 2 | 67.3 | 37.7 | 1.79x | 39.9 | 1.69x |
| 3 | 70.7 | 43.9 | 1.61x | 46.3 | 1.53x |
| 4 | 75.3 | 46.6 | 1.62x | 48.9 | 1.54x |
| 5 | 79.1 | 56.7 | 1.40x | 59.2 | 1.34x |
| 6 | 83.1 | 61.4 | 1.35x | 63.8 | 1.30x |
| 7 | 87.3 | 64.3 | 1.36x | 66.7 | 1.31x |
| 8 | 89.2 | 68.2 | 1.31x | 70.7 | 1.26x |
| 9 | 93.1 | 72.4 | 1.29x | 74.9 | 1.24x |
| 10 | 100.1 | 76.6 | 1.31x | 78.9 | 1.27x |
| 11 | 107.0 | 82.0 | 1.31x | 84.4 | 1.27x |
| 12 | 113.8 | 87.2 | 1.31x | 89.6 | 1.27x |
| 13 | 117.3 | 88.3 | 1.33x | 90.9 | 1.29x |
| 14 | 120.2 | 90.8 | 1.32x | 93.2 | 1.29x |
| 15 | 122.1 | 92.4 | 1.32x | 95.1 | 1.28x |
| 16 | 124.2 | 95.2 | 1.30x | 97.6 | 1.27x |

## Tests
```bash
python3 -m pytest tests/moe/ffn_mxfp8_h6144_i256_e256_top8 -q   # test_ffn_ranks8: 8 GPUs
python3 benchmarks/moe/ffn_mxfp8_h6144_i256_e256_top8/benchmark_ffn.py $(seq 1 16)   # 8 GPUs
```
