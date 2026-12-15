# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The bf16 aux hidden state of a target layer, stored where the draft model reads it.

``dst[i, :8192] = bf16(src[i])`` (round to nearest even, as ``Tensor.to(torch.bfloat16)``) for ``src`` fp32
``[m, 8192]``; ``dst`` is a ``[m, 8192]`` column slice of a wider bf16 buffer (row stride ``ld``). Bit for bit; the
other columns are untouched.
"""
import torch


def aux_hidden_store_reference(src, dst):
    dst.copy_(src.to(torch.bfloat16))
    return dst
