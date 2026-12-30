# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The launch's two stages against fp64, each with the error its arithmetic allows.

A stage-1 value that fp32 sums move across a bf16 or e4m3 rounding boundary changes by a whole e4m3 step, and one such
value can dominate a row's output error; a bound on that error alone is either too tight or says little. So:

The error of the sums is the matrix instruction's. A 128-term step of ``mfma_scale_f32_16x16x128`` errs in proportion to
its largest |a b|, as if the products were aligned to it, not to sum |a b|: alone, on random operands against fp64, at
most 1.27 x 2^-11 max |a b| for operands of both signs (products of normals, block scales, sums that one product
dominates). In units of 2^-24 sum |a b| the same results reach 1225 for products of normals but 8296 where
one product dominates, so no bound in sum |a b| fits both. The bound:

    2^-10 sqrt(sum over the steps of (max |a b|)^2)  +  32 2^-24 sum |a b|

The first term is 1.6 times the largest error on operands of both signs, such as the tests': there the steps' errors have
mean 0 and their rms adds in quadrature up to 24 steps. It is no worst case: products of one sign err toward zero, so
their mean adds linearly, and with one large product a step they reach 1.85 of the 2 allowed. The second term is the
fp32 additions between and after the steps: at most 25 for stage 1 and 20 for a token's picks, each off by at most
2^-24 of a partial sum. So:

1. the kernel's own stage-1 codes and scales (its INTER / ISC mailboxes) must be what some value within that error of the
   fp64 one quantizes to;
2. the output, given those codes, must be bf16 of some value within that error of the fp64 sum over the picks. Where the
   experts cancel this exceeds the bf16 rounding of the small result.

``analyse_ranks`` does the same for the launch on several ranks: the stream and the normalized rows bit for bit, 1. on
every rank, and the output between the sums of the ranks' rounded ends of 2."""
import torch
import torch.distributed as dist

from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import kernel as K
from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8.reference import (H, RI, TOPK, dequant, logits_reference,
                                                                      quantize_mxfp8, top8_margin, top8_reference)

STEP, ADDS = 2.0**-10, 32 * 2.0**-24


def step_errors(a, b):
    """(sum over the 128-term steps of (max |a b| of the step)^2, sum |a b|), for a [M, K] @ b [K, N]."""
    a, bt = a.abs(), b.abs().t()
    sq = [(v[:, None] * bt).view(len(v), len(bt), -1, 128).amax(3).square().sum(2) for v in a.split(4)]
    return torch.cat(sq), a @ bt.t()


def tolerance(sq, mag):
    return sq.sqrt() * STEP + mag * ADDS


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
    gu, mag = q @ W.t(), tolerance(*step_errors(q, W.t()))
    g, u, dg, du = gu[:, :RI], gu[:, RI:], mag[:, :RI], mag[:, RI:]
    a = [torch.sigmoid(g + i * dg) * (g + i * dg) * (u + j * du) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    a = torch.stack(a)
    pad = 4 * 2.0**-23 * a[4].abs()
    return a[4], a.amin(0) - pad, a.amax(0) + pad


def analyse(out, x, raw, gate, bias, scale, st, sraw=None):
    """Per-row numbers of the last launch (its mailboxes are read): a dict of tensors, and the list of violations.
    ``out`` None: stage 1 only, with the ends "low" and "high" of what stage 2 may give."""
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
    y64, yk, sq, mag = (torch.zeros(s, H, dtype=torch.float64, device=x.device) for _ in range(4))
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
        big, total = step_errors(dk, D)
        sq.index_add_(0, r, big * w.square())
        mag.index_add_(0, r, total * w)
    tol = tolerance(sq, mag)
    if outside.any():
        bad.append(f"stage-1 codes outside the interval of the sums' error, by row: {outside.tolist()}")
    # bf16 rounding is monotone: the output lies between the rounded ends
    low, high = ((yk + d).float().bfloat16().double() for d in (-tol, tol))
    if out is None:
        return {"changed": changed, "ref": y64, "own": yk, "low": low, "high": high}, bad
    o = out.double()
    over = (o < low) | (o > high)
    # what is left of the error once the closest bf16 rounding is granted, as a part of the bound
    half = torch.maximum(yk.abs(), o.abs()) * 2.0**-8
    excess = (((o - yk).abs() - half).clamp_min(0) / tol).amax(1)
    if over.any() or not torch.isfinite(o).all():
        bad.append(f"output outside the rounding interval of its own stage-1 codes, by row: {over.sum(1).tolist()}")
    rel = lambda a, b: (a - b).norm(dim=1) / b.norm(dim=1)
    return {"vs_fp64": rel(o, y64), "vs_own_codes": rel(o, yk), "changed": changed, "outside": outside, "ref": y64, "excess": excess}, bad


def total(t, group):
    """The ranks' sum in fp64 (host group)."""
    v = t.double().cpu()
    dist.all_reduce(v, group=group)
    return v.to(t.device)


def normalized(h, post_norm, eps, ulps):
    """bf16(h * inv * post_norm) in fp32, as the launch multiplies; ``inv`` the fp32 1 / rms moved by ``ulps``."""
    inv = (h.double().square().mean(1, keepdim=True) + eps).rsqrt().float()
    return (h.float() * (inv.view(torch.int32) + ulps).view(torch.float32) * post_norm.float()).bfloat16()


def analyse_ranks(out, part, res, raw, sraw, w, scale, eps, st):
    """``analyse`` for the ``ffn`` launch just made on every rank (a collective); its "ref" and "own" are the ranks'
    sums. The settled stream and the MXFP8 rows must be the fp32 arithmetic's bits, 1 / rms within 8 ulp."""
    s, bad = len(res), []
    parts = [torch.empty_like(part, device="cpu").view(torch.uint8) for _ in range(st.tp)]
    dist.all_gather(parts, part.cpu().view(torch.uint8), group=st.group)
    tot = parts[0].view(torch.bfloat16).float()
    for p in parts[1:]:
        tot = tot + p.view(torch.bfloat16).float()
    h = (res.float() + tot.to(res.device)).bfloat16()
    if not torch.equal(mailbox(st, s, "xt").view(torch.int16).view(s, H), h.view(torch.int16)):
        bad.append("the settled stream differs")
    codes = mailbox(st, s, "xqt").view(torch.uint8).view(s, H)
    exps = mailbox(st, s, "xst").view(s, H // 32)
    route = mailbox(st, s, "route").view(s, 2, TOPK)
    kids, at = route[:, 0].sort(1)
    kwt = route[:, 1].contiguous().view(torch.float32).gather(1, at)
    x, found = normalized(h, w.post_norm, eps, 0), torch.zeros(s, dtype=torch.bool, device=h.device)
    for ulps in sorted(range(-8, 9), key=abs):  # the router's rows are not kept: 1 / rms is what gives its weights
        v = normalized(h, w.post_norm, eps, ulps)
        c, z = quantize_mxfp8(v)
        lg = logits_reference(v, w.w_gate)
        wt, ids = top8_reference(lg, w.bias, scale)
        ids, at = ids.sort(1)
        fits = ((ids == kids) & ((wt.gather(1, at) - kwt).abs() <= 2e-6 * kwt)).all(1) | (top8_margin(lg, w.bias) < 1e-5)
        fits &= (c == codes).all(1) & (z == exps).all(1) & ~found
        x[fits], found = v[fits], found | fits
    if not found.all():
        bad.append(f"no 1 / rms gives the normalized rows and routes of rows {torch.nonzero(~found).flatten().tolist()}")
    r, more = analyse(None, x, raw, w.w_gate, w.bias, scale, st, [t[None] for t in sraw])
    low, high, size = (total(v, st.group) for v in (r["low"], r["high"], torch.maximum(r["low"].abs(), r["high"].abs())))
    pad = (size + h.double().abs()) * st.tp * 2.0**-24  # the fp32 additions over the ranks
    low, high = ((h.double() + v).float().bfloat16().double() for v in (low - pad, high + pad))
    over = (out.double() < low) | (out.double() > high)
    if over.any() or not torch.isfinite(out).all():
        bad.append(f"output outside the rounding interval of the ranks' own stage-1 codes, by row: {over.sum(1).tolist()}")
    want, own = (h.double() + total(r[k], st.group) for k in ("ref", "own"))
    rel = lambda b: (out.double() - b).norm(dim=1) / b.norm(dim=1)  # noqa: E731
    return {"vs_fp64": rel(want), "vs_own_codes": rel(own), "changed": r["changed"], "ref": want, "own": own, "x": x}, bad + more
