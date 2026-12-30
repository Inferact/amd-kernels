# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The query projection with its RoPE + e4m3 epilogue and the KV insert, bit for bit against the chain it replaces
(``gemm.mxfp8_common``'s 4-wave bf16 GEMM on the same codes, then ``rope_fp8_kv_insert``; AITER's FlyDSL GEMM too when
importable) at the decode row counts of every launch plan, within ``reference.py``'s tolerance of the torch GEMM;
NaN padding rows and partial KV inserts as the chain writes them; repeats bitwise at 324-768 rows; CUDA graph replay;
every variant compiles on the first call."""

import json
import os
import subprocess
import sys

import pytest
import torch
from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import (
    mxfp8_q_rope_fp8_kv_insert,
    mxfp8_q_rope_fp8_kv_insert_ref,
    plan,
    preshuffle_weight_scale,
)
from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280.kernel import GRID_MAX
from amd_kernels.attention.rope_fp8_kv_insert_h64_d512_rot64 import rope_fp8_kv_insert

N, K, H, D = 32768, 1280, 64, 512
BS = 32
CS_ROWS = 8192
# every launch plan and its edges: 128x128 top halves to 128 rows, 128x256 to 256, 256x256 to 512, 128x256 in three
# rounds to 768, 256x256 in two rounds above; prefill steps (many rounds, a partial last M tile)
ROWS = (1, 16, 31, 64, 255, 256, 257, 324, 432, 512, 513, 576, 612, 640, 641, 666, 720, 768, 769, 1024, 1025, 2049,
        7936, 7937, 8192, 8193, 15744, 16128, 16129, 16384, 16385, 32768)
# the one-round plan edges (128 / 129, 256 / 257, 512 / 513 rows) and multi-round launches (row-major at 7937-8192)
EDGE_ROWS = (1, 128, 129, 256, 257, 288, 512, 513, 666, 1024, 2049, 8000)
REPEAT_ROWS = (324, 384, 432, 512, 576, 612, 640, 666, 720, 768)
F8 = torch.float8_e4m3fn


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("needs gfx950")


def bits(x):
    return x.view(torch.uint8)


class Weight:
    def __init__(self, seed=1):
        from aiter.ops.shuffle import shuffle_weight

        g = torch.Generator(device="cuda").manual_seed(seed)
        w = torch.randn(N, K, generator=g, device="cuda") * 0.05
        b = w.view(N // 32, 32, K // 32, 32)
        e = (b.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448).log2().ceil().add(127).clamp(0, 254)
        self.codes = (b * torch.exp2(127 - e)[:, None, :, None]).reshape(N, K).to(F8)
        self.blocks = e.to(torch.uint8)
        self.rows = self.blocks.repeat_interleave(32, 0).contiguous()
        self.shuffled = shuffle_weight(self.codes, layout=(16, 16))
        self.scale = preshuffle_weight_scale(self.blocks)


@pytest.fixture(scope="module")
def weight():
    require_gfx950()
    return Weight()


def make(m, seed=0, qsi=1.0, ks=1.0, big=False):
    from aiter.ops.shuffle import shuffle_scale_a16w4
    from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, K, generator=g, device="cuda") * (64.0 if big else 1.0)
    codes, scale = quantize_mxfp8(x.bfloat16())
    pad = (m + 31) // 32 * 32
    full = torch.full((pad, K // 32), 127, dtype=torch.uint8, device="cuda")
    full[:m] = scale
    kv = (torch.randn(m, D, generator=g, device="cuda") * 3).bfloat16()
    pos = torch.randint(0, CS_ROWS, (m,), generator=g, device="cuda")
    cs = torch.randn(CS_ROWS, 64, generator=g, device="cuda")
    pages = (2 * m + BS - 1) // BS + 1
    slots = torch.randperm(pages * BS, generator=g, device="cuda")[:m]
    slots[m // 2] = -1
    cache = torch.randint(0, 256, (pages, BS, D), generator=g, dtype=torch.uint8, device="cuda").view(F8)
    return dict(codes=codes, scale_rm=scale, scale=shuffle_scale_a16w4(full, 1, False), kv=kv, pos=pos, cs=cs,
                slots=slots, cache=cache, ks=torch.full((1,), ks, device="cuda"),
                qsi=torch.full((1,), qsi, device="cuda"))  # fmt: skip


def run(w, t, cache=None, n_insert=None):
    m = t["codes"].shape[0]
    q = torch.full((m, H, D), 0x7F, dtype=torch.uint8, device="cuda").view(F8)
    c = t["cache"].clone() if cache is None else cache
    mxfp8_q_rope_fp8_kv_insert(t["codes"], t["scale"], w.shuffled, w.scale, t["kv"], q, c, t["slots"], t["pos"],
                               t["cs"], t["ks"], t["qsi"], n_insert=n_insert)  # fmt: skip
    return q, c


def chain(w, t, gemm, n_insert=None):
    m = t["codes"].shape[0]
    if gemm == "aiter":
        from aiter import gemm_a8w8_blockscale_bpreshuffle

        e8 = torch.float8_e8m0fnu
        y = gemm_a8w8_blockscale_bpreshuffle(t["codes"], w.shuffled, t["scale_rm"].view(e8), w.blocks.view(e8),
                                             dtype=torch.bfloat16)  # fmt: skip
    else:
        from amd_kernels.gemm.mxfp8_common.gemm import _Config, _launch_fourwave

        y = torch.empty(m, N, dtype=torch.bfloat16, device="cuda")
        _launch_fourwave(_Config(256, 256, 128, 1, 1, 1, "4wave"), t["codes"], t["scale"], w.shuffled, w.scale, y)
    q = torch.empty(m, H, D, dtype=F8, device="cuda")
    c = t["cache"].clone()
    slots = t["slots"].clone()
    if n_insert is not None:
        slots[n_insert:] = -1
    rope_fp8_kv_insert(y.view(m, H, D), t["kv"], q, c, slots, t["pos"], t["cs"], t["ks"], t["qsi"])
    return q, c


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("scales", [(1.0, 1.0), (0.37, 2.5)])
@torch.inference_mode()
def test_matches_chain_and_reference(weight, m, scales):
    t = make(m, seed=m, qsi=scales[0], ks=scales[1], big=m == 666)
    q, c = run(weight, t)
    wq, wc = chain(weight, t, "4wave")
    assert torch.equal(bits(q), bits(wq)) and torch.equal(bits(c), bits(wc))
    try:
        aq, ac = chain(weight, t, "aiter")
    except ImportError:
        aq = None
    if aq is not None:
        assert torch.equal(bits(q), bits(aq)) and torch.equal(bits(c), bits(ac))
    rq, rc = mxfp8_q_rope_fp8_kv_insert_ref(t["codes"], t["scale_rm"], weight.codes, weight.rows, t["kv"], t["cache"],
                                            t["slots"], t["pos"], t["cs"], t["ks"], t["qsi"])  # fmt: skip
    assert torch.equal(bits(c), bits(rc))
    d = q.float() - rq.float()
    assert torch.isfinite(q.float()).all()
    assert (d.norm() / rq.float().norm()).item() <= 3e-3
    assert (bits(q) != bits(rq)).float().mean().item() <= 0.05


@pytest.mark.parametrize("m", (100, 200, 256, 257, 288, 384, 512, 513, 666, 1024))
@pytest.mark.parametrize("scale_byte", (0, 127))
@torch.inference_mode()
def test_nan_padding_rows_match_chain(weight, m, scale_byte):
    """Padding rows as a CUDA graph leaves them (codes 0xFF = NaN, any scale): the chain's NaN -> -448 (0xFE) too."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    t = make(m, seed=3 * m)
    pad = m - m // 5
    bits(t["codes"])[pad:] = 0xFF
    t["scale_rm"][pad:] = scale_byte
    full = torch.full(((m + 31) // 32 * 32, K // 32), 127, dtype=torch.uint8, device="cuda")
    full[:m] = t["scale_rm"]
    t["scale"] = shuffle_scale_a16w4(full, 1, False)
    q, c = run(weight, t)
    wq, wc = chain(weight, t, "4wave")
    assert torch.equal(bits(q), bits(wq)) and torch.equal(bits(c), bits(wc))
    assert (bits(q)[pad:] == 0xFE).all()


@pytest.mark.parametrize("m", EDGE_ROWS)
@pytest.mark.parametrize("part", (0, 1))
@torch.inference_mode()
def test_partial_insert_matches_chain(weight, m, part):
    """The first ``n_insert`` KV rows only (none, or about half), skipped slots spread over the waves."""
    t = make(m, seed=5 * m + part)
    t["slots"][::7] = -1
    n_insert = (m + 1) // 2 if part else 0
    q, c = run(weight, t, n_insert=n_insert)
    wq, wc = chain(weight, t, "4wave", n_insert=n_insert)
    assert torch.equal(bits(q), bits(wq)) and torch.equal(bits(c), bits(wc))
    if n_insert == 0:
        assert torch.equal(bits(c), bits(t["cache"]))


@pytest.mark.parametrize("m", REPEAT_ROWS)
@torch.inference_mode()
def test_repeats_bitwise(weight, m):
    t = make(m, seed=7 * m)
    q0, c0 = run(weight, t)
    for _ in range(8):
        q, c = run(weight, t)
        assert torch.equal(bits(q), bits(q0)) and torch.equal(bits(c), bits(c0))


@torch.inference_mode()
def test_graph_replay(weight):
    for m in (100, 200, 324, 612, 720):  # every one-round plan, then multi-round launches
        t = make(m, seed=11)
        q = torch.empty(m, H, D, dtype=F8, device="cuda")
        cache = t["cache"].clone()
        run(weight, t, cache)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mxfp8_q_rope_fp8_kv_insert(t["codes"], t["scale"], weight.shuffled, weight.scale, t["kv"], q, cache,
                                       t["slots"], t["pos"], t["cs"], t["ks"], t["qsi"])  # fmt: skip
        for i in range(3):
            fresh = make(m, seed=100 + i)
            for k in ("codes", "scale", "kv", "pos", "slots"):
                t[k].copy_(fresh[k])
            t["scale_rm"] = fresh["scale_rm"]
            cache.copy_(t["cache"])
            bits(q).fill_(0x7F)
            g.replay()
            want_q, want_c = chain(weight, t, "4wave")
            torch.cuda.synchronize()
            assert torch.equal(bits(q), bits(want_q)) and torch.equal(bits(cache), bits(want_c))


def launch_keys(rows):
    """Host only (meta tensors, the launch stubbed): per row count, the compile key of its launch and the size of the
    RoPE side buffer it passes."""
    import amd_kernels.common.tensor_shim as shim
    from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280 import host

    meta = lambda *s, dtype=torch.bfloat16: torch.empty(s, dtype=dtype, device="meta")  # noqa: E731
    seen = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(host, "_gemm_exe", lambda *key: key)
        mp.setattr(shim, "_run_compiled", lambda key, *args: seen.__setitem__("key", (key, args[3].numel())))
        mp.setattr(torch.cuda, "current_stream", lambda *a: None)
        out = {}
        for m in rows:
            host._mxfp8_q_rope_fp8_kv_insert(
                meta(m, K, dtype=F8), meta((m + 31) // 32 * 32, K // 32, dtype=torch.uint8), meta(N, K, dtype=F8),
                meta(N, K // 32, dtype=torch.uint8), meta(m, D), meta(m, H, D, dtype=F8), meta(4, BS, D, dtype=F8),
                meta(m, dtype=torch.int64), meta(m, dtype=torch.int64), meta(CS_ROWS, 64, dtype=torch.float32),
                meta(1, dtype=torch.float32), meta(1, dtype=torch.float32))  # fmt: skip
            out[m] = seen.pop("key")
    return out


def test_one_round_launches_at_most_512_rows():
    """Host only: launches of 1-512 rows compile the one-round kernel and pass no side buffer; above, the side-buffer
    kernel and its [rows, 64, 64] buffer."""
    for m, ((tiles, top, bs, one_round, *_), side) in launch_keys((1, 128, 129, 256, 257, 512, 513, 768, 1024)).items():
        assert one_round == (m <= 512) and side == (1 if m <= 512 else m * H * 64), (m, one_round, side)
        assert (tiles, top) == (plan(m).tiles, plan(m).top) and bs == BS


def test_row_major_at_32_and_64_parents():
    """Host only: multi-round launches of 7937-8192 and 16129-16384 rows (32 and 64 parents of 256 rows) walk the tiles
    row-major, every other launch keeps the XCD remap."""
    keys = launch_keys((1, 512, 513, 1024, 1025, 2048, 4096, 7936, 7937, 8192, 8193, 15744, 16128, 16129, 16384, 16385,
                        32768))  # fmt: skip
    for m, ((tiles, top, bs, one_round, xcd_remap), _) in keys.items():
        assert xcd_remap == (not (7937 <= m <= 8192 or 16129 <= m <= 16384)), (m, xcd_remap)


def test_entry_rows_end_at_the_package_limit():
    from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_common.host import _ROWS
    from amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280.host import MAX_ROWS

    assert max(hi for _, hi in _ROWS.spans) == MAX_ROWS and MAX_ROWS * H * D < 2**31


@torch.inference_mode()
def test_blocker_declines_what_the_kernel_would_misread(weight):
    """The entry's blocker serves the call as the tests make it and declines each tensor the kernel would read as
    raw bytes of another dtype, row count or device."""
    from amd_kernels.attention import mxfp8_q_rope_fp8_kv_insert_blocker as blocker

    m = 300
    t = make(m)
    q = torch.empty(m, H, D, dtype=F8, device="cuda")
    ok = dict(codes=t["codes"], scale=t["scale"], weight=weight.shuffled, weight_scale=weight.scale, kv=t["kv"],
              q_fp8=q, kv_cache=t["cache"], slot_mapping=t["slots"], positions=t["pos"], cos_sin_cache=t["cs"])
    assert blocker(**ok) is None
    bad = dict(q_fp8=torch.empty(m, H, D, dtype=torch.bfloat16, device="cuda"), kv=t["kv"].float(),
               weight=torch.empty(N, K, dtype=torch.bfloat16, device="cuda"), positions=t["pos"][: m - 1],
               slot_mapping=t["slots"].int(), cos_sin_cache=t["cs"].bfloat16())
    bad["kv_rows"] = ("kv", torch.cat([t["kv"], t["kv"][:1]]))
    bad["cpu"] = ("kv", t["kv"].cpu())
    for name, v in bad.items():
        key, v = v if isinstance(v, tuple) else (name, v)
        assert blocker(**{**ok, key: v}) is not None, name


def test_plan_covers_the_rows():
    for m in range(1, 1025):
        ln = plan(m)
        items = (256 // (64 * ln.tiles[1])) * (1 if ln.top else 256 // (64 * ln.tiles[0]))
        covered = ln.n_work // items // (N // 256) * (128 if ln.top else 256)
        assert ln.top == (m <= 128) and m <= covered < m + 256, (m, ln)
        # one round (a workgroup per work item, a KV row per wave) at exactly 1-512 rows
        assert (ln.n_work <= GRID_MAX) == (m <= 512) and (m > 512 or m <= 4 * ln.n_work), (m, ln)


def scenario():
    from flydsl.compiler.jit_function import MlirCompiler
    from amd_kernels import warm_up

    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    w = Weight()
    bad = []
    for m in (8, 200, 300, 600, 700, 1024, 1, 513, 2049, 8000):
        before = len(late)
        run(w, make(m))
        if len(late) > before:
            bad.append(m)
    torch.cuda.synchronize()
    return {"late": bad, "reported": warm_up.late_compiles(), "warmed": len(warm_up.warmed())}


def test_first_call_warm_up_compiles_every_variant(tmp_path):
    require_gfx950()
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["late"] == [] and result["reported"] == 0 and result["warmed"] == 1, result


if __name__ == "__main__":
    print(json.dumps(scenario()))
