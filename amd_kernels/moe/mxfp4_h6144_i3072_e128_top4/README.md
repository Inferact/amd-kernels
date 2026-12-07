# MXFP4 MoE, H 6144, I 3072, E 128, top-4 (TP1)

## What it does
W4A4 (MXFP4) routed MoE block for TP1 (`H = 6144, I = 3072, E = 128, top-4`, SwiGLU-OAI) with an MXFP8 shared expert
(`6144 x 6144` gate/up + SwiGLU-OAI + `6144 x 3072` down), consuming [ROCm/aiter](https://github.com/ROCm/aiter)
`shuffle_weight (16, 16)` / `e8m0_shuffle` weight layouts. Registered under `amd_kernels.moe.mxfp4_moe_common` for
shape `(6144, 3072, 128, 4)`. Deterministic (no output atomics); relative L2 < 4e-3 vs emulated reference.

## Entry points
- Unified MoE entry: `amd_kernels.moe.mxfp4_moe` / `prepare_mxfp4_moe_weights` / `warm_up_mxfp4_moe`.
- `chain.MoeWeights`, `shared_expert.SharedWeights`, `chain.mxfp4_moe`, `prefill.mxfp4_moe_prefill`: block entry points.

## Performance
MI355X graph replay, full MoE layer (routed + shared + norm/router), median us per call:

| Tokens | Full MoE layer (us) | Routed only (us) |
|---:|---:|---:|
| 2048 | 1006.8 | 853.9 |
| 4096 | 1195.2 | 923.3 |
| 8192 | 1824.3 | 1336.8 |
| 16384 | 3093.4 | 2154.7 |
| 24576 | 4434.3 | 3047.1 |
| 32768 | 5801.8 | 4021.7 |

## Tests
- `python3 -m pytest tests/moe/mxfp4_h6144_i3072_e128_top4 -q`
