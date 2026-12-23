# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Standard SwiGLU + MXFP8 quant: routes a call by the intermediate size (half the gate_up width) to the shape
package (``_ROUTES``)."""

import torch

from amd_kernels.routes import Routes, check, first

_ROUTES = Routes(
    "swiglu_mxfp8",
    {
        2048: "amd_kernels.activation.swiglu_mxfp8_i2048",
        12288: "amd_kernels.activation.swiglu_mxfp8_i12288",
    },
)


def swiglu_mxfp8_shapes() -> frozenset:
    """Intermediate sizes (half the gate_up width)."""
    return _ROUTES.shapes()


def swiglu_mxfp8_blocker(gate_up, code_tile_rows: int = 0) -> str | None:
    """None when a package serves standard SwiGLU + MXFP8 of ``gate_up`` [rows, 2 * inter] bf16."""
    if gate_up.dim() != 2 or gate_up.shape[1] % 2:
        return "swiglu_mxfp8: gate_up must be [rows, 2 * inter]"
    return first(
        _ROUTES.blocker(gate_up.shape[1] // 2),
        None if gate_up.dtype == torch.bfloat16 else "swiglu_mxfp8: needs bf16 gate_up",
        None if gate_up.stride(1) == 1 else "swiglu_mxfp8: gate_up column stride must be 1",
    )


def swiglu_mxfp8(gate_up, code_tile_rows: int = 0, **kwargs):
    """``(codes, scales)`` of standard SwiGLU + MXFP8 quant of ``gate_up``."""
    check(swiglu_mxfp8_blocker(gate_up, code_tile_rows))
    return _ROUTES.package(gate_up.shape[1] // 2).swiglu_mxfp8(gate_up, code_tile_rows, **kwargs)


def warmup_swiglu_mxfp8(inter: int, device=None) -> None:
    _ROUTES.package(inter).warmup_swiglu_mxfp8(device)
