# Standard SwiGLU + MXFP8 quant, I 12288 (gfx950)

## What it does
One launch for standard SwiGLU (``silu(gate) * up`` in fp32, one bf16 rounding) of a split-layout gate_up row
(``[m, 2 x 12288]`` bf16, gate | up, unit column stride, any row stride) and the MXFP8 quant of the result in the
layout the down GEMM reads: e4m3 codes row-major ``[m, 12288]`` or in the decode GEMM's (16, 16) tiles with rows padded
to the tile, E8M0 scales ``[ceil(rows / 32) * 32, 384]`` in AITER's shuffled layout. Numerics
(``reference.py``): fp32 math, one bf16 rounding, then the Triton MXFP8 quantizer; codes and scales equal the
reference bit for bit on finite inputs.

## Entry points
- ``swiglu_mxfp8``: the down GEMM's codes and scales of a gate_up row block.
- ``warmup_swiglu_mxfp8``: compiles all variants before serving or graph capture.

``host.SHAPES`` picks the workgroup shape by row count.

## Performance
Graph replay, 50 distinct inputs, median us; baseline = torch SwiGLU + MXFP8 quantizer.

| Rows | torch SwiGLU + quant us | ours us | speedup |
|---|---|---|---|
| 7 | 14.46 | 2.41 | 6.0x |
| 64 | 21.57 | 3.24 | 6.7x |
| 256 | 40.96 | 6.69 | 6.1x |
| 1024 | 112.31 | 22.14 | 5.1x |
| 2048 | 230.18 | 42.20 | 5.5x |

## Tests
- ``python3 -m pytest tests/activation/swiglu_mxfp8_i12288 -q``
