# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The prologue's workspace records and conv_state against reference.py (ragged batches, no-initial-state sequences)."""

import pytest
import torch
from amd_kernels.attention.kda_prefill_h96_d128 import prologue as P
from amd_kernels.attention.kda_prefill_h96_d128 import reference as R

from .inputs import make_case, require_gfx950

CASES = [
    ("one_chunk", [64], None),
    ("tail", [200], None),
    ("ragged", [300, 64, 130, 5, 2048], None),
    ("tiny", [1, 2, 3, 4, 65], [True, False, True, False, True]),
    ("noinit", [130, 70], [False, False]),
    ("long", [4096], None),
    ("ragged_large", [3000, 1500, 700, 60], [True, False, True, True]),
]
TOL = dict(qg=6e-3, nw=6e-3, kgt=6e-3, aqk=6e-3, u=6e-3, decay=1e-5)


def rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-30)).item()


@pytest.mark.parametrize("name,seq,init", CASES, ids=[c[0] for c in CASES])
@torch.inference_mode()
def test_prologue(name, seq, init):
    require_gfx950()
    c = make_case(seq, init=init)
    cu = c["cu_seqlens"]
    table, _ = R.chunk_table(cu)
    ci = torch.tensor([[n, k] for (n, k, _, _) in table], dtype=torch.int32, device="cuda")
    conv, new_cs = R.conv_reference(c["mixed"], c["conv_weight"], c["conv_state"], c["state_indices"], c["has_initial_state"], cu)
    pro = R.prologue_reference(conv[:, :R.LP], conv[:, R.LP:2 * R.LP], conv[:, 2 * R.LP:], c["raw_g"], c["beta_logit"], c["A_log"],
                               c["dt_bias"], c["lower_bound"], R.SCALE, cu)
    want = R.unpack_workspace(R.pack_workspace(pro))
    cs = c["conv_state"].clone()
    ws = P.prologue(c["mixed"], c["raw_g"], c["beta_logit"], c["A_log"], c["dt_bias"], c["lower_bound"], R.SCALE, c["conv_weight"], cs,
                    c["state_indices"], c["has_initial_state"], cu, ci)
    got = R.unpack_record(ws)
    for key, tol in TOL.items():
        assert not torch.isnan(got[key]).any(), key
        assert rel(got[key], want[key]) <= tol, (key, rel(got[key], want[key]))
    for n in range(len(seq)):
        slot = int(c["state_indices"][n])
        assert torch.equal(cs[slot], new_cs[n]), f"conv_state of sequence {n}"
    untouched = torch.ones(cs.shape[0], dtype=torch.bool)
    untouched[c["state_indices"].long().cpu()] = False
    assert torch.equal(cs[untouched.cuda()], c["conv_state"][untouched.cuda()])


@torch.inference_mode()
def test_deterministic():
    require_gfx950()
    c = make_case([300, 64, 130, 2048])
    cu = c["cu_seqlens"]
    table, _ = R.chunk_table(cu)
    ci = torch.tensor([[n, k] for (n, k, _, _) in table], dtype=torch.int32, device="cuda")
    runs = []
    for _ in range(4):
        cs = c["conv_state"].clone()
        runs.append(P.prologue(c["mixed"], c["raw_g"], c["beta_logit"], c["A_log"], c["dt_bias"], c["lower_bound"], R.SCALE,
                               c["conv_weight"], cs, c["state_indices"], c["has_initial_state"], cu, ci,
                               ws=torch.zeros(R.NH, len(table), R.RECORD_BYTES, dtype=torch.uint8, device="cuda")))
    for r in runs[1:]:
        assert torch.equal(r, runs[0])


@torch.inference_mode()
def test_no_compile_across_sizes(monkeypatch):
    """One compiled kernel serves every token count and sequence count."""
    import flydsl.compiler as flyc

    require_gfx950()
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", type(fn).__name__))
        return real(fn, *args, **kwargs)

    def call(seq):
        c = make_case(seq)
        cu = c["cu_seqlens"]
        table, _ = R.chunk_table(cu)
        ci = torch.tensor([[n, k] for (n, k, _, _) in table], dtype=torch.int32, device="cuda")
        P.prologue(c["mixed"], c["raw_g"], c["beta_logit"], c["A_log"], c["dt_bias"], c["lower_bound"], R.SCALE, c["conv_weight"],
                   c["conv_state"].clone(), c["state_indices"], c["has_initial_state"], cu, ci)

    call([64])
    monkeypatch.setattr(flyc, "compile", counting)
    for seq in ([1], [4096], [300, 5, 2000], [12288], [65] * 7):
        call(seq)
    assert not compiled, compiled


@torch.inference_mode()
def test_prologue_past_2gb():
    """At T > 21747 with ROW = 49376, mixed and beta_logit span > 2 GiB: per-chunk 64-bit rebasing keeps offsets in range."""
    require_gfx950()
    seq = [21_800, 2_205]
    c = make_case(seq, init=[True, True])
    assert c["mixed"].shape[0] * c["mixed"].stride(0) * 2 > (1 << 31)
    cu = c["cu_seqlens"]
    table, _ = R.chunk_table(cu)
    ci = torch.tensor([[n, k] for (n, k, _, _) in table], dtype=torch.int32, device="cuda")
    cs = c["conv_state"].clone()
    ws = P.prologue(c["mixed"], c["raw_g"], c["beta_logit"], c["A_log"], c["dt_bias"], c["lower_bound"], R.SCALE, c["conv_weight"], cs,
                    c["state_indices"], c["has_initial_state"], cu, ci)
    for cid in (0, 340, 341, 342, len(table) - 1):
        n, k, tok0, rows = table[cid]
        slot = int(c["state_indices"][n])
        if k == 0:
            hist = c["conv_state"][slot:slot + 1]
            has1 = c["has_initial_state"][n:n + 1]
        else:
            hist = c["mixed"][tok0 - 3:tok0].t().unsqueeze(0).contiguous()
            has1 = torch.ones(1, dtype=torch.bool, device="cuda")
        cu1 = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
        sidx1 = torch.zeros(1, dtype=torch.int32, device="cuda")
        conv1, _ = R.conv_reference(c["mixed"][tok0:tok0 + rows], c["conv_weight"], hist, sidx1, has1, cu1)
        pro1 = R.prologue_reference(conv1[:, :R.LP], conv1[:, R.LP:2 * R.LP], conv1[:, 2 * R.LP:],
                                    c["raw_g"][tok0:tok0 + rows], c["beta_logit"][tok0:tok0 + rows],
                                    c["A_log"], c["dt_bias"], c["lower_bound"], R.SCALE, cu1)
        want1 = R.unpack_workspace(R.pack_workspace(pro1))
        got1 = R.unpack_record(ws[:, cid:cid + 1])
        for key, tol in TOL.items():
            assert not torch.isnan(got1[key]).any(), (cid, key)
            assert rel(got1[key], want1[key]) <= tol, (cid, key, rel(got1[key], want1[key]))
    for n in range(len(seq)):
        t1 = int(cu[n + 1])
        slot = int(c["state_indices"][n])
        assert torch.equal(cs[slot], c["mixed"][t1 - 3:t1].t()), f"conv_state of sequence {n}"
