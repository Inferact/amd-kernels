# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``relu2_gemm1_mxfp8`` (the family entry): a tensor-parallel rank's GEMM1 (every expert, its columns of W1,
route-major MXFP8 rows) against ``reference.relu2_gemm1_mxfp8``, bit for bit against the expert-parallel GEMM1's
columns of the same routes, under graph replay, and with nothing compiled after its warm-up."""
import json
import os
import subprocess
import sys

import pytest
import torch
from amd_kernels.moe import relu2_gemm1_mxfp8
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, reference as ref

from .workload import make_activation, make_routes, require_gfx950

H, I, TOPK = ref.H, ref.I, ref.TOPK


def _w1(e, cols, seed):
    """Row-major MXFP4 W1 rows ``[e, cols, 4096]`` + e8m0, and the AITER a16w4 layouts the entry reads."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randint(0, 256, (e, cols, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.randint(115, 121, (e, cols, H // 32), dtype=torch.uint8, device="cuda", generator=g)
    return w, s, _shuffled(w, s)


def _shuffled(w, s):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    u8 = torch.uint8
    return (shuffle_weight_a16w4(w, 16, False).view(u8).contiguous(),
            shuffle_scale_a16w4(s.reshape(-1, s.shape[-1]), w.shape[0], False).view(u8).contiguous())


def _check_codes(got, want):
    """Within a 32-column block of equal e8m0, every code is the reference's or one e4m3 step from it (the K sums run
    in another order, so a code near a rounding tie may land on the other side); blocks whose e8m0 differ (an amax
    near a power of two) and differing codes are rare; the mean dequantized cosine stays ~1."""
    (gq, gs), (wq, ws) = got, want
    same = (gs == ws).repeat_interleave(32, dim=1)
    g, w = gq.view(torch.uint8).to(torch.int16), wq.view(torch.uint8).to(torch.int16)
    step = ((g >> 7) == (w >> 7)) & ((g & 0x7F) - (w & 0x7F)).abs().le(1)
    assert bool((step | (g == w) | ~same).all())
    assert (gs != ws).float().mean() <= 1e-3 and (g != w).float().mean() <= 1e-3
    deq = [ref.dequant_mxfp8(q.view(torch.float8_e4m3fn), s) for q, s in (got, want)]
    assert torch.nn.functional.cosine_similarity(*deq, dim=1).mean() >= 0.99999


@pytest.mark.parametrize("cols", [512, 1024])
@pytest.mark.parametrize("n,dist", [(1, "uniform"), (7, "uniform"), (512, "skew"), (2048, "uniform"),
                                    (16384, "uniform")])
@torch.inference_mode()
def test_matches_the_reference(cols, n, dist):
    require_gfx950()
    e = 256
    w, ws, (w1, w1s) = _w1(e, cols, seed=cols)
    xc, xs = make_activation(n, seed=n)
    ids, _ = make_routes(n, dist, seed=n, e=e, global_e=e)
    got = relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids)
    again = relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids)
    assert all(torch.equal(a, b) for a, b in zip(got, again))
    _check_codes(got, ref.relu2_gemm1_mxfp8(xc, xs, w, ws, ids))


@pytest.mark.parametrize("tp", [8, 4])
@torch.inference_mode()
def test_slices_equal_ep_columns(tp):
    """Rank r's rows of a route equal columns ``[r * I / tp, (r + 1) * I / tp)`` of the expert-parallel GEMM1 (the
    prefill tile) of the same route, bit for bit: same K order, same 32-column quant groups."""
    require_gfx950()
    e, n, cols = 32, 1024, I // tp
    g = torch.Generator(device="cuda").manual_seed(7)
    w = torch.randint(0, 256, (e, I, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    ws = torch.randint(115, 121, (e, I, H // 32), dtype=torch.uint8, device="cuda", generator=g)
    full = ExpertWeights.from_row_major(w, ws, torch.zeros((e, H, I // 2), dtype=torch.uint8, device="cuda"),
                                        torch.full((e, H, I // 32), 127, dtype=torch.uint8, device="cuda"))
    xc, xs = make_activation(n, seed=3)
    ids, wt = make_routes(n, "local", seed=3, e=e)
    sid, _, eids, nv = host.moe_sort(ids, wt, 64)
    rows = sid.numel()
    cfg = {k: v for k, v in host.TP_GEMM1_CONFIG.items() if k != "xcd"}  # the served config's tile
    qe, se = host.gemm1_relu2_quant(xc, xs, full, sid, eids, nv, rows=rows, **cfg)
    ce, ee = ref.unpack_rows(qe, se, rows)
    nvalid = int(nv)
    token, slot = (sid[:nvalid] & 0xFFFFFF).long(), (sid[:nvalid] >> 24).long()
    real = token < n
    route = (token * TOPK + slot)[real]
    ce, ee = ce[:nvalid][real], ee[:nvalid][real]
    for r in range(tp):
        w1, w1s = _shuffled(w[:, r * cols:(r + 1) * cols].contiguous(), ws[:, r * cols:(r + 1) * cols].contiguous())
        q, s = relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids)
        assert torch.equal(q[route], ce[:, r * cols:(r + 1) * cols]), r
        assert torch.equal(s[route], ee[:, r * (cols // 32):(r + 1) * (cols // 32)]), r


@torch.inference_mode()
def test_graph_replay():
    """Captured on one batch, replayed on new rows and routes in the same buffers: the eager call's bytes."""
    require_gfx950()
    e, n, cols = 256, 1024, 512
    _, _, (w1, w1s) = _w1(e, cols, seed=11)
    xc, xs = make_activation(n, seed=1)
    ids, _ = make_routes(n, "uniform", seed=1, e=e, global_e=e)
    q = torch.empty((n * TOPK, cols), dtype=torch.uint8, device="cuda")
    s = torch.empty((n * TOPK, cols // 32), dtype=torch.uint8, device="cuda")
    relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids, out_codes=q, out_scales=s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids, out_codes=q, out_scales=s)
    xc2, xs2 = make_activation(n, seed=2)
    ids2, _ = make_routes(n, "skew", seed=2, e=e, global_e=e)
    xc.copy_(xc2), xs.copy_(xs2), ids.copy_(ids2)
    graph.replay()
    torch.cuda.synchronize()
    want = relu2_gemm1_mxfp8(xc2, xs2, w1, w1s, ids2)
    assert torch.equal(q, want[0]) and torch.equal(s, want[1])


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
    bad = []
    for cols in (512, 1024):
        _, _, (w1, w1s) = _w1(256, cols, seed=cols)
        for n in (37, 1, 2048, 16384):
            xc, xs = make_activation(n, seed=n)
            ids, _ = make_routes(n, "uniform", seed=n, e=256, global_e=256)
            before = len(late)
            relu2_gemm1_mxfp8(xc, xs, w1, w1s, ids)
            if len(late) > before:
                bad.append((cols, n))
    torch.cuda.synchronize()
    return {"late": bad, "reported": warm_up.late_compiles()}


def test_warm_up_compiles_nothing_later(tmp_path):
    require_gfx950()
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=1800,
                          env={**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")})
    assert proc.returncode == 0, proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result == {"late": [], "reported": 0}, result


if __name__ == "__main__":
    print(json.dumps(scenario()))
