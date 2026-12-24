# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The launch's two stages against fp64, each with the error its arithmetic allows.

A stage-1 value that fp32 sums move across a bf16 or e4m3 rounding boundary changes by a whole e4m3 step, and one such
value can dominate a row's output error; a bound on that error alone is either too tight or says little. So:

The error of the sums is the matrix instruction's. ``mfma_scale_f32_16x16x128`` on e4m3 operands, alone, on random
operands against fp64 (131072 results each), in units of 2^-24 sum |a b|: rms 139 and max 1838 for one 128-term step,
rms 102 and max 1100 for 2 chained steps, rms 31 and max 197 for 24; a serial fp32 sum has rms 0.1. The rms falls as
1 / sqrt(steps): the steps' errors are independent. The bound takes 2048 2^-24 sum |a b| for each step and adds the
steps in quadrature: above every measured maximum (2048, 1448 and 418 at 1, 2 and 24 steps). So:

1. the kernel's own stage-1 codes and scales (its INTER / ISC mailboxes) must be what some value within that error of the
   fp64 one quantizes to;
2. the output, given those codes, must be bf16 of some value within that error of the fp64 sum over the picks. Where the
   experts cancel this exceeds the bf16 rounding of the small result."""
import torch

from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import kernel as K
from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8.reference import (H, RI, TOPK, dequant, logits_reference,
                                                                      quantize_mxfp8, top8_margin, top8_reference)

STEP = 2048 * 2.0**-24


def step_squares(a, b):
    """sum over the 128-term steps of (sum |a b| of the step)^2, for a [M, K] @ b [K, N]."""
    m = a.abs().view(len(a), -1, 128).transpose(0, 1) @ b.abs().view(-1, 128, b.shape[1])
    return m.square().sum(0)


def mailbox(st, s, name):
    at, n = K.scratch_layout(s)[name]
    return st.scratch[at : at + n].view(torch.int32).view(-1, 2)[:, 0].clone()


def _quant_at(v, code):
    """bf16(v) in e4m3 at the given e8m0 codes [N, 8], as values in units of the scale."""
    b = v.float().bfloat16().float().view(len(v), -1, 32)
    q = (b * torch.exp2(127.0 - code.float())[..., None]).clamp(-448, 448)
    return q.to(torch.float8_e4m3fn).double()


def _stage1(q, w13, w13s):
    W = dequant(w13, w13s)
    gu, mag = q @ W.t(), step_squares(q, W.t()).sqrt() * STEP
    g, u, dg, du = gu[:, :RI], gu[:, RI:], mag[:, :RI], mag[:, RI:]
    a = [torch.sigmoid(g + i * dg) * (g + i * dg) * (u + j * du) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    a = torch.stack(a)
    pad = 4 * 2.0**-23 * a[4].abs()
    return a[4], a.amin(0) - pad, a.amax(0) + pad


def analyse(out, x, raw, gate, bias, scale, st, sraw=None):
    """Per-row numbers of the last launch (its mailboxes are read): a dict of tensors, and the list of violations."""
    s, bad = len(x), []
    lg = logits_reference(x, gate)
    wt, ids = top8_reference(lg, bias, scale)
    sure = top8_margin(lg, bias) > 1e-5
    route = mailbox(st, s, "route").view(s, 2, TOPK)
    kids, kwt = route[:, 0], route[:, 1].contiguous().view(torch.float32)
    same = (kids.sort(1)[0] == ids.sort(1)[0]).all(1)
    if not (same | ~sure).all():
        bad.append(f"top-8 differs in rows {torch.nonzero(~same & sure).flatten().tolist()}")
    got = kwt.gather(1, kids.sort(1)[1])
    rel_w = ((got - wt.gather(1, ids.sort(1)[1])).abs() / got.abs())[same]
    if rel_w.numel() and rel_w.max() > 2e-6:
        bad.append(f"weights off by {rel_w.max().item():.1e}")
    n = TOPK + (sraw is not None)
    codes = mailbox(st, s, "inter")[: n * s * (RI // 4)].view(torch.uint8).view(n, s, RI)
    exps = mailbox(st, s, "isc")[: n * s * (RI // 32)].view(n, s, RI // 32)
    q = dequant(*quantize_mxfp8(x))
    y64, yk, sq = (torch.zeros(s, H, dtype=torch.float64, device=x.device) for _ in range(3))
    changed, outside = (torch.zeros(s, dtype=torch.long, device=x.device) for _ in range(2))
    jobs = [(e, *torch.nonzero(kids == e, as_tuple=True)) for e in kids.unique().tolist()]
    if sraw is not None:
        jobs.append((None, torch.arange(s, device=x.device), torch.full((s,), TOPK, device=x.device)))
    for e, r, k in jobs:
        w13, w13s, w2, w2s = [t[0] for t in sraw] if e is None else [t[e] for t in raw]
        w = torch.ones(len(r), 1, dtype=torch.float64, device=x.device) if e is None else kwt[r, k].double()[:, None]
        h, lo, hi = _stage1(q[r], w13, w13s)
        c, z = codes[k, r].contiguous(), exps[k, r]
        amin = torch.where((lo <= 0) & (hi >= 0), torch.zeros_like(lo), torch.minimum(lo.abs(), hi.abs()))
        zlo, zhi = (quantize_mxfp8(v.float().bfloat16())[1].int() for v in (amin, torch.maximum(lo.abs(), hi.abs())))
        v = c.view(torch.float8_e4m3fn).double().view(len(r), -1, 32)
        ok = (v >= _quant_at(lo, z)) & (v <= _quant_at(hi, z)) & ((z >= zlo) & (z <= zhi))[..., None]
        outside.index_add_(0, r, (~ok).view(len(r), -1).sum(1))
        d64, dk = dequant(*quantize_mxfp8(h.float().bfloat16())), dequant(c, z.to(torch.uint8))
        changed.index_add_(0, r, (d64 != dk).sum(1))
        D = dequant(w2, w2s).t()
        y64.index_add_(0, r, d64 @ D * w)
        yk.index_add_(0, r, dk @ D * w)
        sq.index_add_(0, r, step_squares(dk, D) * w.square())
    o, unit = out.double(), sq.sqrt() * 2.0**-24
    tol = sq.sqrt() * STEP
    if outside.any():
        bad.append(f"stage-1 codes outside the interval of the sums' error, by row: {outside.tolist()}")
    # bf16 rounding is monotone: the output lies between the rounded ends
    low, high = ((yk + d).float().bfloat16().double() for d in (-tol, tol))
    over = (o < low) | (o > high)
    # what is left of the error once the closest bf16 rounding is granted, in the bound's units (it allows 2048)
    half = torch.maximum(yk.abs(), o.abs()) * 2.0**-8
    excess = (((o - yk).abs() - half).clamp_min(0) / unit).amax(1)
    if over.any() or not torch.isfinite(o).all():
        bad.append(f"output outside the rounding interval of its own stage-1 codes, by row: {over.sum(1).tolist()}")
    rel = lambda a, b: (a - b).norm(dim=1) / b.norm(dim=1)
    return {"vs_fp64": rel(o, y64), "vs_own_codes": rel(o, yk), "changed": changed, "outside": outside, "ref": y64, "excess": excess}, bad
