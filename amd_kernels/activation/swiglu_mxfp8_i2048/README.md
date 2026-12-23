# Standard SwiGLU + MXFP8 quant, I 2048 (gfx950)

## What it does
One launch for standard SwiGLU (``silu(gate) * up`` in fp32, one bf16 rounding) of a split-layout gate_up row
(``[m, 2 x 2048]`` bf16, gate | up, unit column stride, any row stride) and the MXFP8 quant of the result in the
layout the down GEMM reads: e4m3 codes row-major ``[m, 2048]`` or in the decode GEMM's (16, 16) tiles with rows padded
to the tile, E8M0 scales ``[ceil(rows / 32) * 32, 64]`` in AITER's shuffled layout. Numerics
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
| 7 | 13.69 | 2.31 | 5.9x |
| 64 | 14.67 | 2.49 | 5.9x |
| 256 | 18.98 | 2.69 | 7.0x |
| 1024 | 33.12 | 5.11 | 6.5x |

## Tests
- ``python3 -m pytest tests/activation/swiglu_mxfp8_i2048 -q``
