# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host-only checks of the fused EP MoE's dispatch (no GPU): the ``compile_fused`` keywords a call picks on both sides
of every tier and option edge, the constants tied to the tier table, and that ``warm_up`` compiles every variant a
call of each option combination can reach (kernel rule 4)."""

import itertools

import pytest
import torch
from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import host

EPR = 49
OPTIONS = ("shared_expert", "fp8_return", "fp4_dispatch", "shared_split", "fp4_gemm2", "reg_epilogue", "record_decode",
           "early_claims", "mixed_blocks")
# every tier edge (both sides) as a token count and as a rows hint
EDGES = (0, 1, 2, 3, 8, 9, 48, 49, 80, 81, 159, 160, 161, 255, 256, 257, 510, 511, 512, 513, 640, 1023, 1024)
HINTS = (None, 8, 9, 48, 49, 160, 161, 255, 256, 510, 511, 512, 513, 768, 1024)


class _Bytes:
    """A weight tensor of ``n`` elements that the call only sizes and views."""

    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n

    def view(self, *args):
        return self


class _Weights:
    def __init__(self, shared_expert):
        self.shared_expert = shared_expert
        self.w13 = _Bytes((EPR + 2 * int(shared_expert)) * 2 * host.I * (host.H // 2))
        self.w13_scale = self.w2 = self.w2_scale = _Bytes(1)

    def routed(self):
        return _Weights(False)


@pytest.fixture
def compiled(monkeypatch):
    """The keywords of every ``compile_fused`` call, in order (nothing compiles or launches)."""
    calls = []
    monkeypatch.setattr(host, "compile_fused", lambda **kw: calls.append(kw))
    monkeypatch.setattr(host, "_run_compiled", lambda *args, **kw: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kw: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kw: None)
    monkeypatch.setattr(host.dist, "barrier", lambda *args, **kw: None)
    return calls


def _pool(**options):
    ep = object.__new__(host.ExpertParallel)
    ep.rank, ep.world, ep.device, ep.epr, ep.group = 0, 8, torch.device("cpu"), EPR, None
    for name in OPTIONS:
        setattr(ep, name, options.get(name, False))
    ep.nslot = host.TOPK + int(ep.shared_expert)
    ep.loc = ep.ready = ep.q = ep.s = None
    ep._rows = 0
    ep.pool_addrs = ep.ctl_addrs = [0] * 8
    return ep


def _call(compiled, ep, m, hint=None, bf16=False):
    """The ``compile_fused`` keywords of a call on ``m`` tokens (``bf16`` rows, else MXFP8)."""
    x = torch.empty((m, host.H), dtype=torch.bfloat16 if bf16 else torch.float8_e4m3fn)
    xs = None if bf16 else torch.empty((m, host.H // 32), dtype=torch.uint8)
    w = _Weights(ep.shared_expert)
    w = w if ep.runs_shared_expert(w, m, hint) else w.routed()
    ids = torch.empty((m, host.TOPK), dtype=torch.int32)
    ep(x, xs, w, torch.empty((m, host.TOPK)), ids, rows_hint=hint)
    return compiled[-1]


def _option_sets():
    sets = [dict(zip(OPTIONS, bits)) for bits in itertools.product((False, True), repeat=len(OPTIONS))]
    return [o for o in sets if (o["fp4_dispatch"] or not o["fp4_gemm2"]) and (o["fp8_return"] or not o["reg_epilogue"])]


def test_fp8_return_bm_is_the_128_row_tier():
    assert host.FP8_RETURN_BM == host.DISPATCH[-1][1][0]
    assert host.config_for(host.DISPATCH[-2][0])[0] < host.FP8_RETURN_BM


@pytest.mark.parametrize("shared_expert", (False, True))
@pytest.mark.parametrize("fp4_dispatch", (False, True))
def test_fp8_return_calls(compiled, shared_expert, fp4_dispatch):
    # the 128-row tier, and 64-row calls sized for FP8_RETURN_FROM tokens or more (with MXFP4 or MXFP8 rows)
    opts = {"shared_expert": shared_expert, "fp4_dispatch": fp4_dispatch}
    on, off = _pool(fp8_return=True, **opts), _pool(**opts)
    for m, hint in itertools.product(EDGES, HINTS):
        sized = host.sized_tokens(m, hint)
        bm = host.config_for(sized)[0]
        want = bm == 128 or (bm == 64 and sized >= host.FP8_RETURN_FROM)
        assert _call(compiled, on, m, hint).get("retfp8", False) == want, (m, hint)
        assert "retfp8" not in _call(compiled, off, m, hint), (m, hint)
    assert _call(compiled, on, 1, 511).get("retfp8") and "retfp8" not in _call(compiled, on, 1, 510)


def test_fp4_dispatch_hint_is_a_tier_edge():
    assert host.FP4_DISPATCH_HINT in [bound for bound, _ in host.DISPATCH]
    assert host._fp4_call(host.FP4_DISPATCH_HINT + 1) and not host._fp4_call(host.FP4_DISPATCH_HINT)


def test_fp4_dispatch_from_the_64_row_tier(compiled):
    # the bound is the 32- / 64-row tier edge: a hint of 161 sends MXFP4 rows to the 64-row tier, 160 does not
    assert host.FP4_DISPATCH_HINT == host.DISPATCH[3][0] == 160
    ep = _pool(shared_expert=True, fp4_dispatch=True)
    kw = _call(compiled, ep, 100, 161)
    assert (kw.get("a4"), kw["bm"]) == (True, 64)
    assert "a4" not in _call(compiled, ep, 80, 160)


@pytest.mark.parametrize("shared_expert", (False, True))
def test_fp4_dispatch_from_a_hint_above_the_bound(compiled, shared_expert):
    on, off = _pool(shared_expert=shared_expert, fp4_dispatch=True), _pool(shared_expert=shared_expert)
    for m, hint in itertools.product(EDGES, HINTS):
        a4 = hint is not None and min(hint, host.MAX_TOKENS) > host.FP4_DISPATCH_HINT
        kw = _call(compiled, on, m, hint)
        assert kw.get("a4", False) == a4, (m, hint)
        assert not a4 or kw["bm"] >= 64, (m, hint)
        assert "a4" not in _call(compiled, off, m, hint), (m, hint)


def test_late_claim_bm_is_the_128_row_tier():
    # early_claims applies below the 128-row tier; the late claim starts inside the 64-row tier
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import kernel

    assert kernel.LATE_CLAIM_BM == host.DISPATCH[-1][1][0]
    assert host.DISPATCH[-2][1][0] < kernel.LATE_CLAIM_BM
    assert kernel.LATE_CLAIM <= host.DISPATCH[-2][0] < kernel.TM + 1


def test_mixed_blocks_from_mix_from(compiled):
    # with mixed_blocks, MXFP4-row calls of the 64-row tier sized for MIX_FROM tokens and more run mixed 64- / 128-row
    # blocks; without it (the default) no call does, every other keyword as with it
    ep = _pool(shared_expert=True, fp4_dispatch=True, mixed_blocks=True)
    off, plain = _pool(shared_expert=True, fp4_dispatch=True), _pool(shared_expert=True, mixed_blocks=True)
    for m, hint in itertools.product(EDGES, HINTS):
        sized = host.sized_tokens(m, hint)
        a4 = hint is not None and min(hint, host.MAX_TOKENS) > host.FP4_DISPATCH_HINT
        mixed = a4 and host.config_for(sized)[0] == 64 and sized >= host.MIX_FROM
        kw, base = _call(compiled, ep, m, hint), _call(compiled, off, m, hint)
        assert kw.get("mix", False) == mixed, (m, hint)
        assert "mix" not in base and {k: v for k, v in kw.items() if k != "mix"} == base, (m, hint)
        assert "mix" not in _call(compiled, plain, m, hint), (m, hint)
    assert _call(compiled, ep, 1, 511).get("mix") and "mix" not in _call(compiled, ep, 1, 510)


@pytest.mark.parametrize("shared_expert", (False, True))
def test_fp4_gemm2_in_the_mxfp4_row_calls(compiled, shared_expert):
    # a4g2 exactly in the calls with MXFP4 rows; the 128-row tier's GEMM2 ring then has A4G2_NB2_128 stages
    on = _pool(shared_expert=shared_expert, fp4_dispatch=True, fp4_gemm2=True)
    off = _pool(shared_expert=shared_expert, fp4_dispatch=True)
    for m, hint in itertools.product(EDGES, HINTS):
        kw, base = _call(compiled, on, m, hint), _call(compiled, off, m, hint)
        assert kw.get("a4g2", False) == kw.get("a4", False), (m, hint)
        assert "a4g2" not in base, (m, hint)
        want_nb2 = host.A4G2_NB2_128 if kw.get("a4g2") and kw["bm"] == 128 else base["nb2"]
        assert kw["nb2"] == want_nb2, (m, hint)
        assert {k: v for k, v in kw.items() if k not in ("a4g2", "nb2")} == {
            k: v for k, v in base.items() if k != "nb2"}, (m, hint)


@pytest.mark.parametrize("shared_expert", (False, True))
@pytest.mark.parametrize("options", ({"fp8_return": True, "fp4_dispatch": True}, {"fp8_return": True},
                                     {"fp4_dispatch": True, "fp4_gemm2": True}), ids=("f8_f4", "f8", "f4_g2"))
def test_reg_epilogue_and_record_decode_calls(compiled, shared_expert, options):
    # reg_epi in the 64-row tier's calls with MXFP4 rows that return MXFP8 rows, dec_rec in the 64- and 128-row tiers'
    # calls with MXFP4 rows; every other keyword as without the options
    on = _pool(shared_expert=shared_expert, reg_epilogue=True, record_decode=True, **options)
    off = _pool(shared_expert=shared_expert, **options)
    for m, hint in itertools.product(EDGES, HINTS):
        kw, base = _call(compiled, on, m, hint), _call(compiled, off, m, hint)
        reg = base.get("retfp8", False) and base.get("a4", False) and base["bm"] == 64
        assert kw.get("reg_epi", False) == reg, (m, hint)
        assert kw.get("dec_rec", False) == (base["bm"] >= 64 and base.get("a4", False)), (m, hint)
        assert {k: v for k, v in kw.items() if k not in ("reg_epi", "dec_rec")} == base, (m, hint)


@pytest.mark.parametrize("options", ({}, {"shared_expert": True}, {"shared_expert": True, "fp4_dispatch": True}),
                         ids=("default", "shared", "shared_fp4"))
def test_early_claims_in_the_64_row_tier(compiled, options):
    # early_claims only in the 64-row tier of a pool with the option; every other keyword as without it
    on, off = _pool(early_claims=True, **options), _pool(**options)
    for m, hint in itertools.product(EDGES, HINTS):
        kw, base = _call(compiled, on, m, hint), _call(compiled, off, m, hint)
        assert kw.get("early_claims", False) == (base["bm"] == 64), (m, hint)
        assert "early_claims" not in base, (m, hint)
        assert {k: v for k, v in kw.items() if k != "early_claims"} == base, (m, hint)


@pytest.mark.parametrize("options", ({}, {"fp4_dispatch": True}, {"fp8_return": True, "fp4_dispatch": True}),
                         ids=("default", "fp4", "fp8_fp4"))
def test_shared_split_in_the_128_row_tier(compiled, options):
    # shared_split exactly in the 128-row tier's calls that run the shared expert; every other keyword as without it
    on, off = _pool(shared_expert=True, shared_split=True, **options), _pool(shared_expert=True, **options)
    for m, hint in itertools.product(EDGES, HINTS):
        kw, base = _call(compiled, on, m, hint), _call(compiled, off, m, hint)
        assert kw.get("shared_split", False) == (base.get("shared_expert", False) and base["bm"] == 128), (m, hint)
        assert "shared_split" not in base, (m, hint)
        assert {k: v for k, v in kw.items() if k != "shared_split"} == base, (m, hint)
    assert "shared_split" not in _call(compiled, _pool(shared_split=True), 768)


def _option_ids(options):
    return ",".join(k for k, v in options.items() if v) or "default"


@pytest.mark.parametrize("options", _option_sets(), ids=_option_ids)
def test_tile_major_is_the_128_row_tier(compiled, options):
    # every pool, the default one included: calls of the 128-row tier (from TILE_MAJOR_FROM) run tile-major XCD runs
    ep = _pool(**options)
    for m, hint in itertools.product(EDGES, HINTS):
        sized = host.sized_tokens(m, hint)
        assert _call(compiled, ep, m, hint).get("tile_major", False) == (sized >= host.TILE_MAJOR_FROM), (m, hint)
    assert _call(compiled, ep, 1, 513).get("tile_major") and "tile_major" not in _call(compiled, ep, 1, 512)
    assert host.config_for(host.TILE_MAJOR_FROM)[0] == host.DISPATCH[-1][1][0]  # the 128-row tier only
    assert host.config_for(host.TILE_MAJOR_FROM - 1)[0] < host.DISPATCH[-1][1][0]


def test_late_retire_is_the_128_row_tier():
    # the routed GEMM2 tiles retire one tile late only in the 128-row tier's MXFP8-return calls
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import kernel

    assert kernel.DRET_BM == host.FP8_RETURN_BM == host.DISPATCH[-1][1][0]


@pytest.mark.parametrize("options", _option_sets(), ids=_option_ids)
def test_warm_up_compiles_every_variant_a_call_reaches(compiled, options):
    ep = _pool(**options)
    ep.warm_up(_Weights(ep.shared_expert))
    warmed = {tuple(sorted(kw.items())) for kw in compiled}
    for m, hint in itertools.product(sorted(set(EDGES) | set(range(0, 1025, 37))), HINTS):
        for bf16 in (False,) if ep.shared_expert else (False, True):
            kw = _call(compiled, ep, m, hint, bf16)
            assert tuple(sorted(kw.items())) in warmed, (m, hint, bf16, kw)
