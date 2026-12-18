# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Contract for the eight-rank all-reduce + Ergo sublayer boundary (hidden 8192).

Reduction: the eight rank partials of the branch (and of the shared expert, when given) are added in rank order 0..7
in fp32 and rounded once to bf16. Boundary, per row in fp32 (``mean`` over the 8192 columns):

- with a shared expert: ``branch = bf16(branch + bf16(shared * rsqrt(mean(shared^2) + eps) * shared_scale))``;
- ``post = branch * rsqrt(mean(branch^2) + eps) * post_weight``;
- ``residual_out = branch_coef * post + residual_coef * residual`` (fp32, stored);
- ``next_input = bf16(residual_out * rsqrt(mean(residual_out^2) + eps) * next_weight)``.

Weights, coefficients and the residual are fp32 ``[8192]`` / ``[rows, 8192]``; the partials and ``next_input`` bf16.

Tolerance of the tests (fp32 summation order and rsqrt differ, so the rounded shared term and branch can land one
bf16 ulp apart): ``residual_out`` within 2^-8 |residual_out| + 2^-7 (|branch_coef * post| + |branch_coef *
post_weight * rsqrt(mean(branch^2) + eps) * shared_term|) of the fp64 evaluation of the same bf16 inputs (the last term:
one ulp of the rounded shared term moving the branch, which matters where branch and shared term cancel),
``next_input`` within one bf16 ulp plus that shift carried through its norm; cosine >= 0.99999 per row; two runs and
graph replays match bit for bit.
"""
import torch


def reduce_reference(parts):
    """bf16 of the fp32 sum of the partials in rank order."""
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.bfloat16()


def boundary_reference(branch, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared=None,
                       shared_scale=None):
    """(residual_out fp64, next_input fp64) of the reduced bf16 ``branch`` (and ``shared``)."""
    h = branch.shape[-1]
    b = branch.double()
    if shared is not None:
        s = shared.double()
        s = s * torch.rsqrt((s * s).sum(-1, keepdim=True) / h + eps) * shared_scale.double()
        b = (b + s.float().bfloat16().double()).float().bfloat16().double()
    post = b * torch.rsqrt((b * b).sum(-1, keepdim=True) / h + eps) * post_weight.double()
    res = branch_coef.double() * post + residual_coef.double() * residual.double()
    nxt = res * torch.rsqrt((res * res).sum(-1, keepdim=True) / h + eps) * next_weight.double()
    return res, nxt
