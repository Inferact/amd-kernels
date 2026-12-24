# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The FFN half of a decode layer on a tensor-parallel rank in one launch: attention all-reduce, residual, RMSNorm,
sigmoid + bias top-8 of 256, MXFP8 1x32 routed and shared experts (H 6144, I 256 a rank), final all-reduce."""
from .host import *  # noqa: F401,F403
from .host import __all__  # noqa: F401
