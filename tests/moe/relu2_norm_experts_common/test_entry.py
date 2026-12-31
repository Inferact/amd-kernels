# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The entry's weights are the package's (row-major and shuffled), its call is bit for bit the package's
``mxfp4_experts`` at the smallest and a large served row count with the reason None there, and calls or weights it
does not serve get a reason (``prepare_*`` returns it), as do layers the fused EP MoE does not serve."""
import pytest
import torch

from amd_kernels.moe import (prepare_relu2_norm_expert_weights, relu2_norm_expert_weights, relu2_norm_experts,
                             relu2_norm_experts_blocker, relu2_norm_experts_shapes)
from amd_kernels.routes import available
from tests.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import workload as wl

needs_gpu = pytest.mark.skipif(not available(), reason="needs gfx950 with FlyDSL")
KEY = (8192, 4096, 8)


@pytest.fixture(scope="module")
def weights():
    if not available():
        pytest.skip("needs gfx950 with FlyDSL")
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights

    ck = wl.make_experts()
    w = relu2_norm_expert_weights(*ck, 8)
    ref = ExpertWeights.from_row_major(*ck)
    return ck, w, ref


def test_shapes():
    assert KEY in relu2_norm_experts_shapes()


@needs_gpu
def test_weights_are_the_package_weights(weights):
    _, w, ref = weights
    assert all(torch.equal(getattr(w, k), getattr(ref, k)) for k in ("w1", "w1_scale", "w2", "w2_scale"))
    shuffled = relu2_norm_expert_weights(w.w1, w.w1_scale, w.w2, w.w2_scale, 8, shuffled=True)
    assert shuffled.w1.data_ptr() == w.w1.data_ptr() and shuffled.n_experts == w.n_experts


@needs_gpu
@pytest.mark.parametrize("m", [1, 1024])
def test_call_is_the_package_call(weights, m):
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import mxfp4_experts

    _, w, ref = weights
    x = (torch.randn(m, 8192, device="cuda") * 0.5).bfloat16()
    ids, tw = wl.make_routes(m, seed=m)
    ns = wl.make_norm_scale()
    out = torch.empty_like(x)
    assert relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS, out=out) is None
    relu2_norm_experts(x, None, w, tw, ids, ns, wl.EPS, out=out)
    direct = mxfp4_experts(x, None, ref, tw, ids, ns, wl.EPS)
    torch.cuda.synchronize()
    assert torch.equal(out, direct)


@needs_gpu
def test_reasons(weights):
    ck, w, _ = weights
    x = torch.zeros(4, 8192, device="cuda", dtype=torch.bfloat16)
    xc, xs = wl.make_activation(4)
    ids, tw = wl.make_routes(4)
    ns = wl.make_norm_scale()
    assert "no kernel for hidden=8192, inter=4096, top_k=6" in prepare_relu2_norm_expert_weights(*ck, 6)
    assert "tokens outside" in prepare_relu2_norm_expert_weights(*ck, 8, tokens=1 << 20)
    assert "x must be contiguous" in relu2_norm_experts_blocker(torch.zeros((), device="cuda", dtype=torch.bfloat16),
                                                                None, w, tw, ids, ns, wl.EPS)
    assert "x must be contiguous" in relu2_norm_experts_blocker(x.t().contiguous().t(), None, w, tw, ids, ns, wl.EPS)
    assert "x without scales must be bf16" in relu2_norm_experts_blocker(x.float(), None, w, tw, ids, ns, wl.EPS)
    assert "x with scales must be" in relu2_norm_experts_blocker(x, xs, w, tw, ids, ns, wl.EPS)
    assert "x_scales must be contiguous" in relu2_norm_experts_blocker(xc, xs[:, :128], w, tw, ids, ns, wl.EPS)
    assert "x_scales must be contiguous" in relu2_norm_experts_blocker(xc, xs.float(), w, tw, ids, ns, wl.EPS)
    assert "x_scales must be contiguous" in relu2_norm_experts_blocker(xc, xs.t().contiguous().t(), w, tw, ids, ns,
                                                                       wl.EPS)
    assert "topk_ids must be" in relu2_norm_experts_blocker(x, None, w, tw, ids[:, :4], ns, wl.EPS)
    assert "topk_weights must be" in relu2_norm_experts_blocker(x, None, w, tw[:, :4], ids, ns, wl.EPS)
    assert "topk_weights must be" in relu2_norm_experts_blocker(x, None, w, tw.half(), ids, ns, wl.EPS)
    assert "norm_scale must be" in relu2_norm_experts_blocker(x, None, w, tw, ids, ns[:4], wl.EPS)
    assert "not built by" in relu2_norm_experts_blocker(x, None, object(), tw, ids, ns, wl.EPS)
    big_x = torch.zeros(1025, 8192, device="cuda", dtype=torch.bfloat16)
    big_ids = torch.zeros(1025, 8, device="cuda", dtype=torch.int32)
    big_tw = torch.ones(1025, 8, device="cuda", dtype=torch.float32)
    assert "return_slots requires" in relu2_norm_experts_blocker(big_x, None, w, big_tw, big_ids, ns, wl.EPS,
                                                                 return_slots=True)
    from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import kernel as K

    rt = torch.zeros(K.T_WORDS, dtype=torch.int32, device="cuda")
    assert relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS, expert_offset=K.RING_BLOCK,
                                      ring_tables=rt, ring_layer=0) is None
    assert "ring_tables" in relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS, ring_tables=rt[:10])
    assert "ring_tables" in relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS, ring_tables=rt.float())
    assert "ring_layer" in relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS,
                                                      ring_tables=rt, ring_layer=K.RING_LAYERS)
    assert "expert_offset" in relu2_norm_experts_blocker(x, None, w, tw, ids, ns, wl.EPS,
                                                         expert_offset=1, ring_tables=rt)
    assert "local experts" in relu2_norm_experts_blocker(x, None, w.first(16), tw, ids, ns[:16], wl.EPS,
                                                         ring_tables=rt)


def test_expert_parallel_reasons():
    from amd_kernels.moe import (prepare_relu2_norm_expert_parallel, relu2_norm_expert_parallel_blocker,
                                 relu2_norm_expert_parallel_shapes)

    kw = dict(hidden=8192, inter=4096, top_k=8)
    assert {(r, *KEY) for r in (2, 4, 8)} <= relu2_norm_expert_parallel_shapes()
    assert relu2_norm_expert_parallel_blocker(0, 8, None, None, **kw) is None
    assert "no kernel for ranks=3" in relu2_norm_expert_parallel_blocker(0, 3, None, None, **kw)
    assert "experts per rank" in relu2_norm_expert_parallel_blocker(0, 8, None, None, experts_per_rank=64, **kw)
    assert "tokens per rank above" in relu2_norm_expert_parallel_blocker(0, 8, None, None, max_tokens=1 << 20, **kw)
    assert "no kernel for ranks=3" in prepare_relu2_norm_expert_parallel(0, 3, None, None, **kw)


def test_expert_parallel_without_push_holds_no_staging_rows(monkeypatch):
    from amd_kernels.moe import prepare_relu2_norm_expert_parallel
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import host

    pools = []

    def alloc(nbytes, device):
        pools.append(nbytes)
        raise MemoryError  # the size is known; no GPU here

    monkeypatch.setattr(host, "_alloc_pool", alloc)
    for push in ({}, {"push": True}, {"push": False}):
        with pytest.raises(MemoryError):
            prepare_relu2_norm_expert_parallel(0, 8, None, None, hidden=8192, inter=4096, top_k=8, **push)
    default, pushing, direct = pools
    assert default == pushing and pushing - direct >= 256 << 20
