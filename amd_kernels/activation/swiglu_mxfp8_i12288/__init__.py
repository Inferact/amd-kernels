# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Standard SwiGLU + MXFP8 quant, I = 12288."""


def __getattr__(name):
    if name in __all__:
        from . import host

        return getattr(host, name)
    raise AttributeError(name)


__all__ = ["swiglu_mxfp8", "warmup_swiglu_mxfp8"]
