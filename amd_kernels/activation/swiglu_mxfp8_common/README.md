# Standard SwiGLU + MXFP8 quant: the op entry

## What it does
One launch for standard SwiGLU (``silu(gate) * up`` in fp32, one bf16 rounding) of a split-layout gate_up row and
the MXFP8 quant of the result in the layout the down GEMM reads. Routes by intermediate size (half the gate_up
width): 2048 (shared expert) and 12288 (dense MLP).

## Entry points
- ``swiglu_mxfp8``: the down GEMM's codes and scales; row-major or (16, 16) tile codes.
- ``swiglu_mxfp8_blocker``: same arguments; None when a package serves the call.
- ``swiglu_mxfp8_shapes``: covered intermediate sizes.
- ``warmup_swiglu_mxfp8``: compile every variant of one intermediate size.

Dispatch: ``_ROUTES`` in ``host.py``.

## Performance
The entry adds only dispatch; each package's README holds its kernel times.

## Tests
``python3 -m pytest tests/activation/swiglu_mxfp8_i2048 tests/activation/swiglu_mxfp8_i12288 -q``
