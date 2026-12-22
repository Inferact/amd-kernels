# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``relu2_gemm2_mxfp8`` (the family entry): a tensor-parallel rank's GEMM2 (every expert, its rows of W2, route-major
bf16 rows) against ``reference.relu2_gemm2_mxfp8``, on an all-gather's K blocks bit for bit as on the rows, bit for
bit against the expert-parallel GEMM2's columns of the same routes, under graph replay, and with nothing compiled after
its warm-up."""
import json
import os
import subprocess
import sys

import pytest
import torch
from amd_kernels.moe import relu2_gemm2_mxfp8
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, reference as ref

from .test_tp_gemm1 import _shuffled
from .workload import make_activation, make_routes, require_gfx950

H, I, TOPK = ref.H, ref.I, ref.TOPK


def _w2(e, cols, seed):
    """Row-major MXFP4 W2 rows ``[e, cols, 2048]`` + e8m0, and the AITER a16w4 layouts the entry reads."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randint(0, 256, (e, cols, I // 2), dtype=torch.uint8, device="cuda", generator=g)
    s = torch.randint(115, 121, (e, cols, I // 32), dtype=torch.uint8, device="cuda", generator=g)
    return w, s, _shuffled(w, s)


def _intermediate(routes, seed):
    """MXFP8 ReLU² rows ``[routes, 4096]`` (u8 codes, e8m0)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, s = ref.quantize_mxfp8(ref.relu2(torch.randn((routes, I), device="cuda", generator=g)))
    return q.view(torch.uint8), s


def _blocks(codes, scales, tp, row0, extra):
    """The rows as an all-gather's K blocks ``[tp, rows, 4096 / tp]`` starting at row ``row0`` of slots that hold
    ``extra`` more rows, every other byte NaN in e4m3 and e8m0."""
    routes, w = codes.shape[0], I // tp
    slot_c = torch.full((tp, row0 + routes + extra, w), 0xFF, dtype=torch.uint8, device="cuda")
    slot_s = torch.full((tp, row0 + routes + extra, w // 32), 0xFF, dtype=torch.uint8, device="cuda")
    slot_c[:, row0:row0 + routes] = codes.view(routes, tp, w).transpose(0, 1)
    slot_s[:, row0:row0 + routes] = scales.view(routes, tp, w // 32).transpose(0, 1)
    return slot_c[:, row0:row0 + routes], slot_s[:, row0:row0 + routes]


@pytest.mark.parametrize("cols", [1024, 2048])
@pytest.mark.parametrize("n,dist", [(1, "uniform"), (7, "uniform"), (512, "skew"), (2048, "uniform"),
                                    (16384, "uniform")])
@torch.inference_mode()
def test_matches_the_reference(cols, n, dist):
    require_gfx950()
    e = 256
    w, ws, (w2, w2s) = _w2(e, cols, seed=cols)
    q, s = _intermediate(n * TOPK, seed=n)
    ids, _ = make_routes(n, dist, seed=n, e=e, global_e=e)
    got = relu2_gemm2_mxfp8(q, s, w2, w2s, ids)
    assert torch.equal(got, relu2_gemm2_mxfp8(q, s, w2, w2s, ids))
    want = ref.relu2_gemm2_mxfp8(q, s, w, ws, ids)
    assert torch.nn.functional.cosine_similarity(got.float(), want.float(), dim=1).min() >= 0.99999


@pytest.mark.parametrize("tp", [8, 4])
@torch.inference_mode()
def test_blocks_equal_rows(tp):
    """The K blocks of an all-gather's slots (a strided view among NaN rows) give the rows' output bit for bit."""
    require_gfx950()
    e, n, cols = 256, 2048, H // tp
    _, _, (w2, w2s) = _w2(e, cols, seed=5)
    q, s = _intermediate(n * TOPK, seed=5)
    ids, _ = make_routes(n, "skew", seed=5, e=e, global_e=e)
    bq, bs = _blocks(q, s, tp, row0=1000, extra=3000)
    assert torch.equal(relu2_gemm2_mxfp8(bq, bs, w2, w2s, ids), relu2_gemm2_mxfp8(q, s, w2, w2s, ids))


@pytest.mark.parametrize("tp", [8, 4])
@torch.inference_mode()
def test_slices_equal_ep_columns(tp):
    """Rank r's row of a route equals columns ``[r * H / tp, (r + 1) * H / tp)`` of the expert-parallel GEMM2 (the
    prefill tile) of the same route, bit for bit: same K order, same bf16 rounding."""
    require_gfx950()
    e, n, cols = 32, 1024, H // tp
    g = torch.Generator(device="cuda").manual_seed(9)
    w1 = torch.randint(0, 256, (e, I, H // 2), dtype=torch.uint8, device="cuda", generator=g)
    w1s = torch.randint(115, 121, (e, I, H // 32), dtype=torch.uint8, device="cuda", generator=g)
    w2 = torch.randint(0, 256, (e, H, I // 2), dtype=torch.uint8, device="cuda", generator=g)
    w2s = torch.randint(115, 121, (e, H, I // 32), dtype=torch.uint8, device="cuda", generator=g)
    full = ExpertWeights.from_row_major(w1, w1s, w2, w2s)
    xc, xs = make_activation(n, seed=4)
    ids, wt = make_routes(n, "local", seed=4, e=e)
    bm, _, _, _, tn, pf2, nb2, nwv, _, _ = host.PREFILL_CONFIG
    sid, swt, eids, nv = host.moe_sort(ids, wt, bm)
    rows = sid.numel()
    cfg = {k: v for k, v in host.TP_GEMM1_CONFIG.items() if k != "xcd"}
    qe, se = host.gemm1_relu2_quant(xc, xs, full, sid, eids, nv, rows=rows, **cfg)
    slots = host.gemm2_slots(qe, se, full, sid, swt, eids, nv, n, bm=bm, tn=tn, pf=pf2, nbuf=nb2, hot=True, nwv=nwv)
    ce, ee = ref.unpack_rows(qe, se, rows)
    nvalid = int(nv)
    token, slot = (sid[:nvalid] & 0xFFFFFF).long(), (sid[:nvalid] >> 24).long()
    real = token < n
    route = (token * TOPK + slot)[real]
    q = torch.empty((n * TOPK, I), dtype=torch.uint8, device="cuda")
    s = torch.empty((n * TOPK, I // 32), dtype=torch.uint8, device="cuda")
    q[route], s[route] = ce[:nvalid][real].view(torch.uint8), ee[:nvalid][real]
    want = slots.view(n * TOPK, H)
    for r in range(tp):
        w, ws = _shuffled(w2[:, r * cols:(r + 1) * cols].contiguous(), w2s[:, r * cols:(r + 1) * cols].contiguous())
        got = relu2_gemm2_mxfp8(q, s, w, ws, ids)
        assert torch.equal(got, want[:, r * cols:(r + 1) * cols]), r


@torch.inference_mode()
def test_graph_replay():
    """Captured on one batch, replayed on new rows and routes in the same buffers: the eager call's bytes."""
    require_gfx950()
    e, n, tp = 256, 1024, 8
    cols = H // tp
    _, _, (w2, w2s) = _w2(e, cols, seed=11)
    q, s = _intermediate(n * TOPK, seed=1)
    bq, bs = _blocks(q, s, tp, row0=64, extra=64)
    ids, _ = make_routes(n, "uniform", seed=1, e=e, global_e=e)
    out = torch.empty((n * TOPK, cols), dtype=torch.bfloat16, device="cuda")
    relu2_gemm2_mxfp8(bq, bs, w2, w2s, ids, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        relu2_gemm2_mxfp8(bq, bs, w2, w2s, ids, out=out)
    q2, s2 = _intermediate(n * TOPK, seed=2)
    ids2, _ = make_routes(n, "skew", seed=2, e=e, global_e=e)
    bq2, bs2 = _blocks(q2, s2, tp, row0=64, extra=64)
    bq.copy_(bq2), bs.copy_(bs2), ids.copy_(ids2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, relu2_gemm2_mxfp8(q2, s2, w2, w2s, ids2))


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
    for tp in (8, 4):
        _, _, (w2, w2s) = _w2(256, H // tp, seed=tp)
        for n in (37, 1, 2048, 16384):
            q, s = _intermediate(n * TOPK, seed=n)
            ids, _ = make_routes(n, "uniform", seed=n, e=256, global_e=256)
            for layout in ("rows", "blocks"):
                a = (q, s) if layout == "rows" else _blocks(q, s, tp, row0=8, extra=8)
                before = len(late)
                relu2_gemm2_mxfp8(*a, w2, w2s, ids)
                if len(late) > before:
                    bad.append((tp, n, layout))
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
