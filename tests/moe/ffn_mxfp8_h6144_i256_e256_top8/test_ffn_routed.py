# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The routed-MoE launch against ``reference.py``: every width, garbage in scratch and output, repeats and CUDA-graph
replay bit for bit, a late CTA, a wait that expires."""
import time

import pytest
import torch

from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import (Build, FfnState, ffn_routed, shuffle_shared,
                                                            unsupported_reason)
from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import kernel as K
from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8.reference import E, H, RI, TOPK, quantize_mxfp8

from .checks import analyse, mailbox

SCALE = 2.5
WIDTHS = (1, 2, 3, 4, 5, 8, 12, 16)


def shuffled(w13, w13s, w2, w2s):
    """AITER's experts layout (vLLM ``shuffle_mxfp8_moe_weights``)."""
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    return (shuffle_weight(w13.clone(), is_guinterleave=True, gate_up=True).contiguous(),
            shuffle_scale(w13s.reshape(-1, H // 32), E, is_guinterleave=True, gate_up=True).contiguous(),
            shuffle_weight(w2.clone(), is_guinterleave=True, gate_up=False).contiguous(),
            shuffle_scale(w2s.reshape(-1, RI // 32)).contiguous())


@pytest.fixture(scope="module")
def m():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    g = torch.Generator(device="cuda").manual_seed(0)

    def rnd(rows, k, std):
        # a different power of two a 32-block, so a wrong scale cannot pass
        v = torch.randn(rows, k, device="cuda", generator=g) * std
        v = v * torch.exp2(torch.randint(-3, 4, (rows, k // 32), device="cuda", generator=g)).repeat_interleave(32, 1)
        return quantize_mxfp8(v)

    d = {"gate": torch.randn(E, H, device="cuda", generator=g) * 0.02,
         "bias": torch.randn(E, device="cuda", generator=g) * 0.05, "norm": torch.ones(H)}
    for n, rows, k, std in (("w13", E * 2 * RI, H, 0.02), ("w2", E * H, RI, 0.05)):
        c, s = rnd(rows, k, std)
        d[n], d[n + "_scale"] = c.view(E, -1, k), s.view(E, -1, k // 32)
    r = {k: v.cuda() for k, v in d.items() if isinstance(v, torch.Tensor)}
    raw = [r[k].view(torch.uint8) for k in ("w13", "w13_scale", "w2", "w2_scale")]
    fused = shuffled(*raw)
    gate, bias = r["gate"].bfloat16().contiguous(), r["bias"].float().contiguous()
    why = unsupported_reason("cuda", w_gate=gate, bias=bias, w13=fused[0], w13s=fused[1], w2=fused[2], w2s=fused[3])
    if why:
        pytest.skip(why)
    # the shared expert: another draw of an expert's shape (a routed expert's bytes would hide a wrong address)
    sraw = [raw[0][:1].flip(1), raw[1][:1].flip(1), raw[2][:1].flip(1), raw[3][:1].flip(1)]
    sraw = [t.contiguous() for t in sraw]
    return {"raw": raw, "w": (gate, bias, *fused), "norm": r["norm"].float(), "sraw": sraw,
            "shared": shuffle_shared(*[t[0] for t in sraw])}


def make_x(n, seed, norm):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(n, H, device="cuda", generator=g) * norm).bfloat16()
    x[seed % n, 64:96] = 0  # an all-zero 32-block
    return x


def make_state():
    st = FfnState("cuda")
    st.scratch.fill_(0xFE)  # no word carries a live tag; nothing may rely on zeros
    return st


def run(st, m, x, slot=0, **kw):
    out = torch.full_like(x, float("nan"))
    st.step_begin()
    ffn_routed(st, x, *m["w"], slot=slot, out=out, **kw)
    return out


def check(out, x, m, st, shared=False):
    """The launch just made (``checks.analyse`` reads its mailboxes)."""
    if st.failed():  # a wait gave up: no later result of this process means anything
        pytest.exit("WAIT EXPIRED: " + "; ".join(st.failures()[:4]), returncode=3)
    r, bad = analyse(out, x, m["raw"], *m["w"][:2], SCALE, st, m["sraw"] if shared else None)
    line = f"S={len(x)} max rel L2 vs fp64 {r['vs_fp64'].max():.2e}, vs its own stage-1 codes {r['vs_own_codes'].max():.2e}, "
    line += f"changed stage-1 values {r['changed'].tolist()}, sum error beyond bf16 {r['excess'].max():.2f} of the bound"
    print(line)
    assert not bad, (bad, line)


@pytest.mark.parametrize("shared", (False, True))
@pytest.mark.parametrize("n", WIDTHS)
def test_matches_reference(m, n, shared):
    st = make_state()
    for seed in range(4):
        x = make_x(n, seed, m["norm"])
        check(run(st, m, x, slot=seed * 85, shared=m["shared"] if shared else None), x, m, st, shared=shared)


def test_shared_expert_repeats_bit_for_bit_and_late_cta(m):
    st = make_state()
    x = make_x(4, 11, m["norm"])
    want = run(st, m, x, shared=m["shared"])
    for i in range(20):
        assert torch.equal(run(st, m, x, slot=i, shared=m["shared"]).view(torch.int16), want.view(torch.int16))
    for cta in (47, 48, 176, 192, 199, 255):  # the shared gate / up runs on 192 .. 199
        key = Build(rows=4, shared=True, fault_ticks=200_000, fault_epoch=int(st.epoch) + 1, fault_cta=cta)
        assert torch.equal(run(st, m, x, shared=m["shared"], key=key).view(torch.int16), want.view(torch.int16))
    assert not st.failed()


def test_same_experts_for_every_token(m):
    for n in (4, 8, 16):
        st = make_state()
        x = make_x(1, 5, m["norm"]).expand(n, H).contiguous()
        out = run(st, m, x)
        check(out, x, m, st)
        assert (out.view(torch.int16) == out[:1].view(torch.int16)).all()


@pytest.mark.parametrize("shared", (False, True))
def test_every_pick_another_expert(m, shared):
    """16 rows pick 128 experts, the most a launch can hold: a row is the sum of its experts' gate rows."""
    st = make_state()
    picks = torch.randperm(E, generator=torch.Generator().manual_seed(1))[:16 * TOPK].view(16, TOPK).cuda()
    x = (m["w"][0].float()[picks].sum(1) * 2).bfloat16()
    check(run(st, m, x, shared=m["shared"] if shared else None), x, m, st, shared=shared)
    assert mailbox(st, 16, "route").view(16, 2, TOPK)[:, 0].unique().numel() == 16 * TOPK


@pytest.mark.parametrize("n", (1, 4, 8))
def test_repeats_and_graph_replay_bit_for_bit(m, n):
    st, calls = make_state(), 12
    xs = [make_x(n, 100 + i, m["norm"]) for i in range(calls)]
    outs = [torch.empty_like(x) for x in xs]
    st.step_begin()
    for i, x in enumerate(xs):
        ffn_routed(st, x, *m["w"], slot=i, out=outs[i])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        st.step_begin()
        for i, x in enumerate(xs):
            ffn_routed(st, x, *m["w"], slot=i, out=outs[i])
    first = None
    for rnd in range(20):
        for o in outs:
            o.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        got = torch.stack(outs).view(torch.int16)
        first = got.clone() if first is None else first
        assert torch.equal(got, first), rnd
    for i, x in enumerate(xs):
        out = run(st, m, x, slot=200)
        assert torch.equal(out.view(torch.int16), outs[i].view(torch.int16))
        check(out, x, m, st)


def test_nan_row_ends_and_leaves_the_others(m):
    """The other rows are what they are when the NaN row is an ordinary one, up to the order of the experts' sum."""
    st = make_state()
    x = make_x(8, 3, m["norm"])
    want = run(st, m, x).double()
    check(want.bfloat16(), x, m, st)
    x[2] = float("nan")
    out = run(st, m, x).double()
    assert not st.failed()
    rows = torch.arange(8, device="cuda") != 2
    assert ((out - want)[rows].abs() <= 2**-7 * want[rows].abs() + 2e-4 * want[rows].square().mean().sqrt()).all()


@pytest.mark.parametrize("cta", (0, 48, 175, 176, 179, 255))
def test_a_late_cta_changes_nothing(m, cta):
    st = make_state()
    x = make_x(4, 7, m["norm"])
    want = run(st, m, x)
    key = Build(rows=4, fault_ticks=200_000, fault_epoch=2, fault_slot=0, fault_cta=cta)  # 2 ms
    got = run(st, m, x, key=key)
    assert not st.failed()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_an_expired_wait_fails_the_rank_and_ends(m):
    st = make_state()
    x = make_x(4, 7, m["norm"])
    run(st, m, x)
    run(st, m, x, key=Build(rows=4, fault_ticks=1_200_000_000, fault_epoch=2, fault_slot=0, fault_cta=48))  # 12 s
    torch.cuda.synchronize()
    assert st.failed() and st.flags[0] == 1 and st.failures()
    t0 = time.time()
    run(st, m, x)
    torch.cuda.synchronize()
    assert st.failed() and time.time() - t0 < 2


def test_layout_regions_do_not_overlap():
    spans = sorted((o, o + b) for s in range(1, K.st.MAX_S + 1) for o, b in K.scratch_layout(s).values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    assert spans[-1][1] <= K.scratch_bytes() and TOPK == 8
