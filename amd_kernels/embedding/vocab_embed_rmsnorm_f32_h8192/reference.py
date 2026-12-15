# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The fp32 embedding lookup and the first block's input RMSNorm of a model with an fp32 residual stream.

``residual = table[ids]`` (fp32, bit for bit the checkpoint rows; ids outside [0, V) give zero rows, as the masked
vocabulary-parallel lookup with its all-reduce), ``normed = bf16((residual * rsqrt(mean(residual^2) + eps)) * w)``
with fp32 math (vLLM ``RMSNorm`` on an fp32 input, then the cast to the projection dtype). Tolerance: residual bit
for bit; normed within one bf16 ulp of this fp32 reference (the sum of squares is added in a different order and the
hardware rsqrt differs in the last fp32 bit); two runs are bit for bit equal.
"""
import torch


def vocab_embed_rmsnorm_reference(table, ids, weight, eps):
    v = table.shape[0]
    valid = (ids >= 0) & (ids < v)
    res = table[ids.long().clamp(0, v - 1)].float()
    res[~valid] = 0
    var = res.pow(2).mean(-1, keepdim=True)
    normed = ((res * torch.rsqrt(var + eps)) * weight.float()).to(torch.bfloat16)
    return res, normed
