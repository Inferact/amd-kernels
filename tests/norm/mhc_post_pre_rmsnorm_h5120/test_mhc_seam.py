# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
import json
import os
import subprocess
import sys

import pytest
import torch
from amd_kernels.norm.mhc_post_pre_rmsnorm_h5120 import mhc_post_pre_rmsnorm, pack_gate_weight, warmup_mhc_post_pre_rmsnorm
from amd_kernels.norm.mhc_post_pre_rmsnorm_h5120 import host
from amd_kernels.norm.mhc_post_pre_rmsnorm_h5120.host import _coalesced_config, _config
from amd_kernels.norm.mhc_post_pre_rmsnorm_h5120.reference import (
    dequantize_mxfp8,
    mhc_post_pre_rmsnorm_reference,
    quantize_mxfp8_reference,
)

H = 5120
KW = dict(rms_eps=1e-6, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6, hc_post_mult=1.5, norm_eps=1e-6)
ROWS = (1, 16, 20, 32, 64, 100, 128, 192, 256, 320, 384, 448, 512, 768, 1024, 2048, 4096)


def cos(a, b):
    """Minimum per-row cosine; a row that is zero in both is 1."""
    a, b = a.float().flatten(1).double(), b.float().flatten(1).double()
    return (((a * b).sum(1) + 1e-30) / (a.norm(dim=1) * b.norm(dim=1) + 1e-30)).min()


def make(m, seed=0, post=True, pre=True):
    g = torch.Generator(device="cuda").manual_seed(seed + m)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    scale = torch.exp2(torch.randint(-3, 4, (m, 1, 1), device="cuda", generator=g).float())
    d = dict(
        residual=(r(m, 4, H) * scale).bfloat16(),
        fn=r(24, 4 * H) * 0.02,
        hc_scale=torch.tensor([0.5, 0.7, 0.9], device="cuda"),
        hc_base=r(24) * 0.3,
        norm_weight=(r(H) * 0.5 + 1).bfloat16(),
    )
    if post:
        d.update(sublayer_out=(r(m, H) * scale[:, 0]).bfloat16(), post_mix=torch.rand(m, 4, 1, device="cuda", generator=g),
                 comb_mix=torch.softmax(r(m, 4, 4), -1))
    if pre:
        d["pre_mix"] = torch.rand(m, 4, device="cuda", generator=g)
    return d


def run(d, **kw):
    return mhc_post_pre_rmsnorm(d["residual"], pack_gate_weight(d["fn"]), d["hc_scale"], d["hc_base"], d["norm_weight"],
                                **{k: d[k] for k in ("sublayer_out", "post_mix", "comb_mix", "pre_mix") if k in d},
                                **KW, **kw)


def ref(d):
    return mhc_post_pre_rmsnorm_reference(
        d["residual"], d["fn"], d["hc_scale"], d["hc_base"], 1e-6, 1e-6, 1e-6, 1.5, 20, d.get("pre_mix"),
        d.get("sublayer_out"), d.get("post_mix"), d.get("comb_mix"), d["norm_weight"], 1e-6,
    )


def check(d, out, quant):
    rr, rpost, rcomb, rout, rpre = ref(d)
    ro, post, comb, y, npre = out[:5]
    assert torch.isfinite(y.float()).all()
    assert cos(ro, rr) >= 0.99999 and cos(post, rpost) >= 0.99999 and cos(npre, rpre) >= 0.99999
    assert cos(comb, rcomb) >= 0.99999 and (comb - rcomb).abs().max() < 5e-4
    assert cos(y, rout) >= 0.99999
    if quant:
        codes, scale = out[5], out[6]
        qc, qs = quantize_mxfp8_reference(y)
        assert torch.equal(codes.view(torch.uint8), qc.view(torch.uint8)) and torch.equal(scale, qs)
        assert cos(dequantize_mxfp8(codes, scale), y) >= 0.999


def same(a, b):
    return all(torch.equal(x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x,
                           z.view(torch.uint8) if z.dtype == torch.float8_e4m3fn else z) for x, z in zip(a, b))


@pytest.mark.parametrize("m", ROWS)
def test_contract_and_repeat(m):
    d = make(m)
    out = run(d, quant=True)
    torch.cuda.synchronize()
    check(d, out, True)
    for _ in range(3):
        assert same(run(d, quant=True), out)


@pytest.mark.parametrize("m", (16, 256))
@pytest.mark.parametrize("post,pre", ((False, False), (False, True), (True, False)))
def test_variants(m, post, pre):
    d = make(m, post=post, pre=pre)
    out = run(d)
    check(d, out, False)
    if post:
        assert not torch.equal(out[0], d["residual"])
    else:
        assert out[0] is d["residual"]


@pytest.mark.parametrize("m", (16, 256))
def test_aux_mean(m):
    d = make(m)
    out = run(d, aux_mean=True)
    rr = ref(d)[0]
    assert torch.equal(out[-1], rr.float().mean(1).bfloat16()) or cos(out[-1], rr.float().mean(1)) >= 0.99999
    assert same(out[:5], run(d))


def _repeats(m, post=False, n=3, pre=True, **kw):
    """The seam with a carried pre gate (``pre``), MXFP8 on (without the post-mix: the Engram layers' attention seam):
    bitwise equal over n repeats of the same inputs."""
    d = make(m, post=post, pre=pre)
    out = run(d, quant=True, **kw)
    torch.cuda.synchronize()
    return all(same(run(d, quant=True, **kw), out) for _ in range(n))


@pytest.mark.parametrize("aux", (False, True))
@pytest.mark.parametrize("m", (16, 256, 288, 384, 512, 576, 720))
def test_nopost_pre_repeat_where_served(m, aux):
    """Wherever mhc_common serves the no-post call with a carried pre gate (mhc_post_pre_rmsnorm_blocker given that
    call), it repeats bitwise."""
    from amd_kernels.norm import mhc_post_pre_rmsnorm_blocker

    residual = torch.empty(m, 4, H, dtype=torch.bfloat16, device="meta")
    pre_mix = torch.empty(m, 4, device="meta")
    if mhc_post_pre_rmsnorm_blocker(residual, pre_mix=pre_mix, aux_mean=aux) is not None:
        pytest.skip(f"mhc_common does not serve this call at {m} rows")
    assert _repeats(m, aux_mean=aux)


@pytest.mark.parametrize("m", (512, 720, 1024))
def test_post_aux_repeat(m):
    """mhc_common serves the aux_mean variant at any row count; with the post-mix it repeats bitwise there."""
    assert _repeats(m, post=True, aux_mean=True)


@pytest.mark.parametrize("aux", (False, True))
@pytest.mark.parametrize("m", (512, 720))
def test_nopost_ident_repeat_large_m(m, aux):
    """Without a pre_mix (collapse is stream 0) the no-post call stays on ``kernel.py`` and repeats in every tier."""
    assert _repeats(m, pre=False, aux_mean=aux)


@pytest.mark.parametrize("aux", (False, True))
@pytest.mark.parametrize("m", (385, 512, 576, 720, 1024))
def test_nopost_pre_repeat_large_m(m, aux):
    """The no-post call with a carried pre gate repeats bitwise above 384 rows too (``kernel_coalesced``)."""
    assert _repeats(m, aux_mean=aux)


@pytest.mark.parametrize("aux", (False, True))
@pytest.mark.parametrize("quant", (False, True))
@pytest.mark.parametrize("post", (False, True))
@pytest.mark.parametrize("m", (289, 300, 400, 719, 1000, 1025, 2000))
def test_coalesced_variants(m, post, quant, aux):
    d = make(m, post=post)
    out = run(d, quant=quant, aux_mean=aux)
    check(d, out, quant)
    if not post:
        assert out[0] is d["residual"]
    if aux:
        assert cos(out[-1], out[0].float().mean(1)) >= 0.99999
    assert same(out, run(d, quant=quant, aux_mean=aux))


@pytest.mark.parametrize("m,post", ((289, True), (384, True), (400, True), (720, True), (1100, True), (289, False),
                                    (384, False)))
def test_coalesced_against_split_layout(m, post, monkeypatch):
    """Against ``kernel.py`` at the same rows (without the post-mix only up to 384 rows, where it repeats): the new
    residual and the MXFP8 scales bitwise, the gates within 3e-6, the layer input within one bf16 ulp (its rstd sums
    the splits' partials in another order)."""
    d = make(m, post=post)
    got = run(d, quant=True)
    monkeypatch.setattr(host, "_coalesced_config", lambda m, ident_pre: None)
    want = run(d, quant=True)
    assert torch.equal(got[0], want[0]) and torch.equal(got[6], want[6])
    for g, w in zip(got[1:3] + got[4:5], want[1:3] + want[4:5]):
        assert (g - w).abs().max() <= 3e-6
    y, yw = got[3].float(), want[3].float()
    assert ((y - yw).abs() <= yw.abs() * 2.0 ** -7).all()


@pytest.mark.parametrize("post", (False, True))
@pytest.mark.parametrize("m", (289, 384, 385, 512, 513, 720, 721, 816, 817, 1024, 1025, 2048))
def test_coalesced_repeat_10(m, post):
    """Ten repeats bitwise for every (quant, aux_mean) pair, both coalesced configurations (edge 1024 / 1025) and
    ``_config``'s tier edges above 288 rows."""
    d = make(m, post=post)
    for quant in (False, True):
        for aux in (False, True):
            out = run(d, quant=quant, aux_mean=aux)
            for _ in range(10):
                assert same(run(d, quant=quant, aux_mean=aux), out), (m, post, quant, aux)


@pytest.mark.parametrize("post", (False, True))
@pytest.mark.parametrize("m", (336, 720))
def test_coalesced_graph_replay(m, post):
    """The coalesced kernel's block hand-off re-arms itself: graph replays with changed inputs match eager calls."""
    d = make(m, post=post)
    run(d, quant=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run(d, quant=True)
    for i in range(3):
        fresh = make(m, seed=30 + i, post=post)
        for k in ("residual", "sublayer_out", "pre_mix"):
            if k in d:
                d[k].copy_(fresh[k])
        eager = run(d, quant=True)
        for t in out if post else out[1:]:  # without the post-mix out[0] is the residual itself
            t.view(torch.uint8).fill_(255) if t.dtype in (torch.uint8, torch.float8_e4m3fn) else t.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert same(out, eager), i


def test_carried_gate_above_288_rows_runs_the_coalesced_kernel(monkeypatch):
    """Host only (CPU tensors, launches stubbed): the kernel each call compiles, per variant and row count."""
    keys = []
    monkeypatch.setattr(host, "_kernel_exe", lambda *k: ("split",) + k)
    monkeypatch.setattr(host, "_coalesced_exe", lambda *k: ("coalesced",) + k)
    monkeypatch.setattr(host, "_run_compiled", lambda exe, *a: keys.append(exe))
    monkeypatch.setattr(host, "_scratch_for", lambda dev, rt: (torch.empty(1), torch.empty(1)))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    fn, w = torch.empty(4, host.CHUNKS, 3, 4, 16, 8, dtype=torch.bfloat16), torch.empty(H, dtype=torch.bfloat16)
    for m in (1, 288, 289, 384, 385, 720, 1024, 4096):
        for post in (False, True):
            for ident in (False, True):
                kw = {} if ident else {"pre_mix": torch.empty(m, 4)}
                if post:
                    kw.update(sublayer_out=torch.empty(m, H, dtype=torch.bfloat16), post_mix=torch.empty(m, 4),
                              comb_mix=torch.empty(m, 16), residual_out=torch.empty(m, 4, H, dtype=torch.bfloat16))
                host._mhc_post_pre_rmsnorm(torch.empty(m, 4, H, dtype=torch.bfloat16), fn, torch.empty(3),
                                           torch.empty(24), w, **KW, quant=True, **kw)  # fmt: skip
                want = (("coalesced", 10, 8 if m <= 1024 else 4, post) if not ident and m > 288
                        else ("split",) + _config(m) + (post, ident))  # fmt: skip
                assert keys.pop()[: len(want)] == want, (m, post, ident)


def scenario():
    """A fresh process: after each variant's first call (its warm-up), calls at every tier compile nothing."""
    from flydsl.compiler.jit_function import MlirCompiler

    from amd_kernels import warm_up

    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    bad = []
    for m in (16, 200, 288, 289, 300, 384, 385, 512, 600, 720, 816, 817, 1024, 1025, 2048):
        for post in (False, True):
            for pre in (False, True):
                for aux in (False, True):
                    before = len(late)
                    run(make(m, post=post, pre=pre), quant=True, aux_mean=aux)
                    if len(late) > before:
                        bad.append((m, post, pre, aux))
    torch.cuda.synchronize()
    return {"late": bad, "reported": warm_up.late_compiles()}


def test_first_call_warm_up_fresh_process(tmp_path):
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["late"] == [] and result["reported"] == 0, result


def test_zero_rows_and_partial_block():
    d = make(20)
    d["residual"][3].zero_()
    d["sublayer_out"][3].zero_()
    out = run(d, quant=True)
    assert (out[3][3] == 0).all() and (out[6][3] == 0).all()
    check(d, out, True)


def test_graph_poison_change_and_repeat():
    m = 128
    d = make(m)
    run(d, quant=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = run(d, quant=True)
    for i in range(3):
        d["residual"].copy_(make(m, seed=10 + i)["residual"])
        d["sublayer_out"].copy_(make(m, seed=20 + i)["sublayer_out"])
        eager = run(d, quant=True)
        for t in out:
            t.view(torch.uint8).fill_(255) if t.dtype in (torch.uint8, torch.float8_e4m3fn) else t.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert same(out, eager)
        check(d, out, True)


def test_dispatch_grid_within_cus():
    for m in range(16, 4097, 16):
        rt, ks, waves = _config(m)
        assert (m // 16 + (m % 16 > 0)) * ks <= 256 or ks == 1
        assert 160 % ks == 0 and (160 // ks) % waves == 0
        cc = _coalesced_config(m, False)
        if cc is not None:
            ks, waves = cc
            assert 8 * ks <= 128 and H % (256 * ks) == 0 and 16 % waves == 0  # a block waits on 8 * ks workgroups


def test_warmup_covers_every_size():
    from flydsl.compiler.jit_function import MlirCompiler

    from amd_kernels import warm_up

    warm_up.set_auto(True)  # tests/__init__.py turns it off for the single-size tests
    orig = MlirCompiler.compile
    try:
        warmup_mhc_post_pre_rmsnorm()

        def unexpected(*a, **kw):
            raise AssertionError("compile after warm-up")

        MlirCompiler.compile = unexpected
        for m in (16, 64, 128, 256, 384, 512, 768):
            d = make(m)
            run(d, quant=True)
            run(d)
        torch.cuda.synchronize()
    finally:
        MlirCompiler.compile = orig
        warm_up.set_auto(False)


if __name__ == "__main__":
    print(json.dumps(scenario()))
