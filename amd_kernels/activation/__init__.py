# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Activation op entries. Callers import ops from here only (``amd_kernels/README.md``, "Op entries"); each family's
``__all__`` is re-exported."""

from amd_kernels.routes import available

from . import clamp_silu_mul_mxfp8_common  # noqa: F401
from .clamp_silu_mul_mxfp8_common import *  # noqa: F403
from . import swiglu_mxfp8_common  # noqa: F401
from .swiglu_mxfp8_common import *  # noqa: F403

__all__ = sorted({"available", *clamp_silu_mul_mxfp8_common.__all__, *swiglu_mxfp8_common.__all__})
