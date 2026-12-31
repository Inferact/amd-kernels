# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The full FFN launch (both all-reduces, residual, norm, routed and shared experts) on 8 ranks: against the reference,
equal on every rank, a replayed graph with a late rank, a wait that expires on one rank."""
import time

import torch
import torch.distributed as dist

from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import Build, FfnState, FfnWeights, ffn, shuffle_shared
from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8.reference import (E, H, RI, logits_reference, moe_reference,
                                                                      quantize_mxfp8, rms_norm_reference,
                                                                      stream_reference, top8_margin)
from tests.multi_gpu8 import run_on_8_gpus

from .checks import analyse_ranks, total

SCALE, EPS, WORLD = 2.5, 1e-5, 8
BF = torch.bfloat16


def load(rank, dev):
    """(raw row-major experts, raw shared expert, FfnWeights); gate, bias and norm equal on every rank."""
    from .test_ffn_routed import shuffled

    g = torch.Generator(device=dev).manual_seed(0)
    gate = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(BF)
    bias, norm = torch.randn(E, device=dev, generator=g) * 0.05, torch.rand(H, device=dev, generator=g) * 1.5 + 0.25
    g.manual_seed(1 + rank)
    raw, sraw = [], []
    for rows, k, std in ((2 * RI, H, 0.02), (H, RI, 0.05)):
        c, s = quantize_mxfp8(torch.randn((E + 1) * rows, k, device=dev, generator=g) * std)
        c, s = c.view(E + 1, rows, k), s.view(E + 1, rows, k // 32)
        raw += [c[:E].contiguous(), s[:E].contiguous()]
        sraw += [c[E].contiguous(), s[E].contiguous()]
    w = FfnWeights(gate.to(BF).contiguous(), bias.float().contiguous(), *shuffled(*raw), shared=shuffle_shared(*sraw),
                   post_norm=norm.to(BF).contiguous())
    return raw, sraw, w


def inputs(rank, dev, s, seed):
    g = torch.Generator(device=dev).manual_seed(10_000 + seed)
    res = torch.randn(s, H, device=dev, generator=g).to(BF)
    g.manual_seed(20_000 + 100 * seed + rank)
    return (torch.randn(s, H, device=dev, generator=g) * 0.1).to(BF), res


def reference(part, res, raw, sraw, w):
    """(h, the ranks' summed MoE output in fp64, the rows whose top-8 is no near tie)."""
    h = stream_reference([total(part, None)], res)
    x = rms_norm_reference(h, w.post_norm, EPS)
    y = moe_reference(x, w.w_gate, w.bias, raw, sraw, SCALE)
    return h.double(), total(y, None), top8_margin(logits_reference(x, w.w_gate), w.bias) > 1e-5


def same_on_ranks(t):
    mine = t.cpu().contiguous().view(torch.uint8)  # gloo has no int16
    outs = [torch.empty_like(mine) for _ in range(WORLD)]
    dist.all_gather(outs, mine)
    return all(torch.equal(outs[0], o) for o in outs)


def _matches(rank, errors):
    dev = torch.device("cuda", rank)
    raw, sraw, w = load(rank, dev)
    st = FfnState(dev, rank, tp=WORLD, group=dist.group.WORLD)
    st.scratch.fill_(0xFE)
    for s in (4, 8, 12, 2, 1, 11, 16):
        for seed in range(3):
            part, res = inputs(rank, dev, s, seed)
            out = torch.full_like(res, float("nan"))
            st.step_begin()
            ffn(st, w, part, res, slot=3 + seed, out=out)
            torch.cuda.synchronize()
            if st.failed():
                errors.append(f"rank {rank} S={s}: {st.failures()[:3]}")
                return
            h, y, sure = reference(part, res, raw, sraw, w)
            r, bad = analyse_ranks(out, part, res, raw, sraw, w, SCALE, EPS, st)
            errors += [f"rank {rank} S={s} seed={seed}: {b}" for b in bad]
            err = (out.double() - (h + y))[sure]
            rms = y[sure].square().mean(1, keepdim=True).sqrt()
            # one bf16 rounding of the stream, and the MoE sum's own error
            bad = err.abs() > 2**-8 * (h + y)[sure].abs() + 0.05 * rms
            if not torch.isfinite(out).all() or bad.any():
                errors.append(f"rank {rank} S={s} seed={seed}: {int(bad.sum())} columns off")
            if not same_on_ranks(out):
                errors.append(f"rank {rank} S={s} seed={seed}: ranks differ")
            if rank == 0:
                print(f"S={s} seed={seed} rel L2 {r['vs_fp64'].max():.2e}, vs the ranks' own stage-1 codes "
                      f"{r['vs_own_codes'].max():.2e}, max err / MoE rms {(err.abs() / rms).max().item():.3f}", flush=True)
    st.close()


def _replay(rank, errors):
    dev = torch.device("cuda", rank)
    _, _, w = load(rank, dev)
    for s in (4, 8, 16):
        st = FfnState(dev, rank, tp=WORLD, group=dist.group.WORLD)
        n = 12
        io = [inputs(rank, dev, s, 50 + i) for i in range(n)]
        outs = [torch.empty_like(r) for _, r in io]
        late = Build(rows=s, shared=True, tp=WORLD, fault_rank=3, fault_epoch=5, fault_slot=6, fault_ticks=300_000)

        def step():
            st.step_begin()
            for i, (p, r) in enumerate(io):
                # slot 6 has the hook on every rank: rank 3 stalls 3 ms, once, at epoch 5
                ffn(st, w, p, r, slot=i, out=outs[i], key=late if i == 6 else None)

        step()
        torch.cuda.synchronize()
        want = torch.stack(outs).view(torch.int16).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for i in range(200):
            graph.replay()  # not synchronized: the ranks drift apart
            if i % 20 == 19:
                torch.cuda.synchronize()
                if st.failed() or not torch.equal(torch.stack(outs).view(torch.int16), want):
                    errors.append(f"rank {rank} S={s} replay {i}: failed={st.failed()} {st.failures()[:2]}")
                    return
        if not same_on_ranks(torch.stack(outs)):
            errors.append(f"rank {rank} S={s}: ranks differ")
        dist.barrier()
        st.close()


def _entry(rank, errors):
    from amd_kernels import moe

    dev = torch.device("cuda", rank)
    _, sraw, w = load(rank, dev)
    st = moe.prepare_ffn_launch_state(dev, dist.group.WORLD, rank, hidden=H, intermediate=RI, experts=E, top_k=8)
    assert not isinstance(st, str), st
    bound = moe.prepare_ffn_launch_weights(st, w_gate=w.w_gate, bias=w.bias, w13=w.w13, w13s=w.w13s, w2=w.w2,
                                           w2s=w.w2s, shared=sraw, post_norm=w.post_norm)
    assert not isinstance(bound, str), bound
    for s in (4, 16):
        part, res = inputs(rank, dev, s, 7)
        st.step_begin()
        got, want = moe.ffn_launch(st, bound, part, res, slot=0), ffn(st, w, part, res, slot=1)
        if not torch.equal(got.view(torch.int16), want.view(torch.int16)) or st.failed():
            errors.append(f"rank {rank} S={s}: the entry differs from the package's launch")
    dist.barrier()
    st.close()


def _expires(rank, errors):
    """Rank 5 stalls 12 s in the MoE all-reduce (CTA 60's expert), or in the attention's (CTA 1's slice, which rank 1 adds
    from 12 rows). There rank 0 launches 6 s later: the others give up, its own waits all end in time."""
    dev = torch.device("cuda", rank)
    _, _, w = load(rank, dev)
    for s, cta, late in ((4, 60, 0), (16, 60, 0), (4, 1, 6), (16, 1, 6)):
        st = FfnState(dev, rank, tp=WORLD, group=dist.group.WORLD)
        part, res = inputs(rank, dev, s, 1)
        st.step_begin()
        dist.barrier()
        if rank == 0:
            time.sleep(late)
        ffn(st, w, part, res, slot=0, key=Build(rows=s, shared=True, tp=WORLD, fault_rank=5, fault_epoch=1,
                                                fault_slot=0, fault_cta=cta, fault_ticks=1_200_000_000))  # 12 s > 10 s
        at_once = st.failed()  # on the launch's stream, whatever the other ranks still do
        dist.barrier()
        if rank == 0:
            if not at_once or (late and st.failures()):
                errors.append(f"S={s} CTA {cta}: rank 0 right after its launch: {at_once} {st.failures()[:2]}")
            st.health[0] = 0  # the flags alone must tell rank 0
        if not st.failed():
            errors.append(f"rank {rank} S={s} CTA {cta}: a stalled peer did not fail this rank")
        dist.barrier()
        st.close()


def test_matches_reference_on_8_ranks():
    run_on_8_gpus(_matches, timeout=200)


def test_the_entry_on_8_ranks():
    run_on_8_gpus(_entry, timeout=120)


def test_graph_replay_with_a_late_rank():
    run_on_8_gpus(_replay, timeout=120)


def test_an_expired_wait_fails_every_rank():
    run_on_8_gpus(_expires, timeout=150)
