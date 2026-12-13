# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``mxfp4_experts`` against ``reference.experts_reference`` at the served token counts and routings."""
import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, mxfp4_experts, reference as ref

from .workload import EPS, TOKENS, make_activation, make_experts, make_norm_scale, make_routes, require_gfx950

COS_MIN = 0.99999
ROW_COS_MIN = 0.9999


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()


@pytest.fixture(scope="module")
def experts():
    require_gfx950()
    raw = make_experts()
    return raw, ExpertWeights.from_row_major(*raw), make_norm_scale()


def check(experts, xc, xs, ids, wt):
    raw, w, ns = experts
    got = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS)
    expected = ref.experts_reference(xc, xs, *raw, wt, ids, ns, EPS)
    assert torch.isfinite(got.float()).all()
    live = expected.double().norm(dim=1) > 0
    assert (got[~live] == 0).all()
    if live.any():
        assert cosine(got, expected) >= COS_MIN
        row = torch.nn.functional.cosine_similarity(got.double(), expected.double(), dim=1)
        assert row[live].min() >= ROW_COS_MIN
    return got


@pytest.mark.parametrize("dist", ["uniform", "skew", "local"])
@pytest.mark.parametrize("n", TOKENS)
@torch.inference_mode()
def test_matches_reference_and_repeats(experts, n, dist):
    _, w, ns = experts
    xc, xs = make_activation(n, seed=n)
    ids, wt = make_routes(n, dist, seed=n)
    got = check(experts, xc, xs, ids, wt)
    assert torch.equal(got, mxfp4_experts(xc, xs, w, wt, ids, ns, EPS))
    # the fused launch (GEMM1, GEMM2 and combine) equals the separate launches bit for bit and leaves its counters at 0
    slots = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS, return_slots=True)
    assert torch.equal(got, host.combine_slots(slots, ids, wt, ns, EPS))
    assert not host.ready_counters(xc.device).any()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS)
    for _ in range(3):
        replayed.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(replayed, got)


@pytest.mark.parametrize("n", [2, 7, 17, 49, 97, 193, 250, 449, 500, 1000])
@torch.inference_mode()
def test_every_dispatch_tier(experts, n):
    xc, xs = make_activation(n, seed=100 + n)
    ids, wt = make_routes(n, "local", seed=100 + n)
    check(experts, xc, xs, ids, wt)


@torch.inference_mode()
def test_slots_and_combine(experts):
    raw, w, ns = experts
    n = 40
    xc, xs = make_activation(n, seed=3)
    ids, wt = make_routes(n, "local", seed=3)
    slots = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS, return_slots=True)
    expected = ref.experts_reference(xc, xs, *raw, wt, ids, ns, EPS, return_slots=True)
    assert slots.shape == (n, 8, 8192) and slots.dtype == torch.bfloat16
    assert cosine(slots, expected) >= COS_MIN
    normed = torch.stack([ref.rmsnorm_slot(slots[:, s], ns[ids[:, s].clamp(min=0).long()], EPS)
                          for s in range(8)], 1)
    combined = host.combine_slots(slots, ids, wt, ns, EPS)
    assert cosine(combined, ref.weighted_sum(normed, wt, ids, ns.shape[0])) >= 0.999999


@torch.inference_mode()
def test_bf16_input_and_unrouted_tokens(experts):
    raw, w, ns = experts
    n = 64
    g = torch.Generator(device="cuda").manual_seed(9)
    x = torch.randn((n, 8192), device="cuda", generator=g).bfloat16()
    ids, wt = make_routes(n, "uniform", seed=9)
    ids[::5] = -1  # tokens with no local route
    got = mxfp4_experts(x, None, w, wt, ids, ns, EPS)
    xc, xs = ref.quantize_mxfp8(x)
    expected = ref.experts_reference(xc, xs, *raw, wt, ids, ns, EPS)
    assert cosine(got, expected) >= COS_MIN
    assert (got[::5] == 0).all()


@pytest.mark.parametrize("n", [1, 9, 256, 1024])
@torch.inference_mode()
def test_expert_offset_takes_global_ids(experts, n):
    """Global ids of rank 3 (experts 96..127 of 256) with ``expert_offset=96`` equal the local ids bit for bit, other
    ranks' experts included."""
    _, w, ns = experts
    xc, xs = make_activation(n, seed=n + 7)
    g = torch.Generator(device="cuda").manual_seed(n)
    glob = torch.rand((n, 256), device="cuda", generator=g).topk(8, dim=1).indices.int()
    wt = torch.rand((n, 8), device="cuda", generator=g) * 2
    local = torch.where((glob >= 96) & (glob < 128), glob - 96, torch.full_like(glob, -1))
    want = check(experts, xc, xs, local, wt)
    assert torch.equal(mxfp4_experts(xc, xs, w, wt, glob, ns, EPS, expert_offset=96), want)


@pytest.fixture(scope="module")
def experts64():
    require_gfx950()
    raw = make_experts(seed=3, e=64)
    return raw, ExpertWeights.from_row_major(*raw), make_norm_scale(seed=3, e=64)


@pytest.mark.parametrize("dist", ["uniform", "local"])
@pytest.mark.parametrize("n", [1, 16, 448, 1024])
@torch.inference_mode()
def test_sixty_four_local_experts(experts64, n, dist):
    """TP4 + EP4: 64 of 256 experts per rank, the sort's full wave of counters."""
    xc, xs = make_activation(n, seed=n + 64)
    ids, wt = make_routes(n, dist, seed=n + 64, e=64)
    check(experts64, xc, xs, ids, wt)


@pytest.mark.parametrize("dist", ["uniform", "skew"])
@pytest.mark.parametrize("n", [1025, 2048, 4096])
@torch.inference_mode()
def test_prefill_size_calls(experts, n, dist):
    """Above ``MAX_TOKENS`` (separate launches, device-side sort): against the reference, with bf16 rows quantized by
    the kernel equal to MXFP8 rows passed in, and the router's global ids with ``expert_offset``."""
    raw, w, ns = experts
    g = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn((n, 8192), device="cuda", generator=g).bfloat16()
    xc, xs = ref.quantize_mxfp8(x)
    ids, wt = make_routes(n, dist, seed=n)
    got = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS)
    expected = ref.experts_reference(xc, xs, *raw, wt, ids, ns, EPS)
    live = expected.double().norm(dim=1) > 0
    assert torch.isfinite(got.float()).all() and (got[~live] == 0).all()
    assert cosine(got, expected) >= COS_MIN
    # the per-row floor of the 1,024-token tests, one decade lower: thousands of rows reach further into the tail
    row = torch.nn.functional.cosine_similarity(got.double(), expected.double(), dim=1)
    assert row[live].min() >= 0.9998
    assert torch.equal(mxfp4_experts(x, None, w, wt, ids, ns, EPS), got)
    glob = torch.where(ids >= 0, ids + 96, torch.full_like(ids, 7))  # rank 3's experts, others on rank 0
    assert torch.equal(mxfp4_experts(xc, xs, w, wt, glob, ns, EPS, expert_offset=96), got)


@torch.inference_mode()
def test_prefill_path_equals_fused_launch(experts):
    """The separate launches of prefill-size calls give the fused launch's bits at 1,024 tokens."""
    _, w, ns = experts
    n = 1024
    xc, xs = make_activation(n, seed=11)
    ids, wt = make_routes(n, "skew", seed=11)
    out = torch.empty((n, 8192), dtype=torch.bfloat16, device="cuda")
    host._experts_large(xc, xs, w, wt, ids, ns, EPS, out, 0)
    assert torch.equal(out, mxfp4_experts(xc, xs, w, wt, ids, ns, EPS))


@torch.inference_mode()
def test_prefill_above_2gib_slots_boundary(experts):
    """Calls at n >= 16384 (where unchunked SLOTS would exceed 0x7FFFFFFF bytes) chunk cleanly without corruption."""
    _, w, ns = experts
    n = 16384
    xc, xs = make_activation(n, seed=16384)
    ids, wt = make_routes(n, "uniform", seed=16384)
    ids[0] = -1
    ids[-1] = -1
    got = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS)
    half = n // 2
    ref_lo = mxfp4_experts(xc[:half], xs[:half], w, wt[:half], ids[:half], ns, EPS)
    ref_hi = mxfp4_experts(xc[half:], xs[half:], w, wt[half:], ids[half:], ns, EPS)
    assert torch.equal(got[:half], ref_lo)
    assert torch.equal(got[half:], ref_hi)
    assert (got[0] == 0).all() and (got[-1] == 0).all()


@torch.inference_mode()
def test_zero_eps_unrouted_slots_no_nan(experts):
    """Unrouted slots contribute zero even with eps == 0.0 (no 0 * rsq(0) NaN)."""
    _, w, ns = experts
    n = 32
    xc, xs = make_activation(n, seed=21)
    ids, wt = make_routes(n, "uniform", seed=21)
    ids[::3] = -1
    got = mxfp4_experts(xc, xs, w, wt, ids, ns, 0.0)
    assert torch.isfinite(got.float()).all()
    assert (got[::3] == 0).all()
