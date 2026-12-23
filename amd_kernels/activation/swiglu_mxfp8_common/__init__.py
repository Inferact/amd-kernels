# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Standard SwiGLU + MXFP8 quant entry (``host._ROUTES``)."""

from .host import swiglu_mxfp8, swiglu_mxfp8_blocker, swiglu_mxfp8_shapes, warmup_swiglu_mxfp8

__all__ = ["swiglu_mxfp8", "swiglu_mxfp8_blocker", "swiglu_mxfp8_shapes", "warmup_swiglu_mxfp8"]
