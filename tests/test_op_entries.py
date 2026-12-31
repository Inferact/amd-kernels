# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The shape-agnostic op entries (``amd_kernels.routes``, one per op contract): each routes a call by the shape key it
reads from its tensors to the registered shape package, and declines an uncovered call with a reason. Host metadata
only (meta tensors, a stand-in package): no GPU."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

import amd_kernels.activation as activation
import amd_kernels.attention as attention
import amd_kernels.engram as engram
import amd_kernels.gemm as gemm
import amd_kernels.indexer as indexer
import amd_kernels.moe as moe
import amd_kernels.norm as norm
import amd_kernels.sampling as sampling
from amd_kernels.gemm.mxfp8_common import gemm as G
from amd_kernels.routes import Routes

ROUTES = {
    f"{mod.__name__}.{name}": routes
    for mod in (sys.modules[m] for m in sorted(sys.modules) if m.startswith("amd_kernels.") and "_common." in m)
    for name, routes in vars(mod).items()
    if isinstance(routes, Routes)
}


def meta(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


F8, U8 = torch.float8_e4m3fn, torch.uint8


def linear(m, n, k, out_dtype=torch.bfloat16):
    return G.mxfp8_linear_blocker(meta(m, k), meta(n, k, dtype=F8), None, out_dtype)


def codes(m, n, k):
    return G.mxfp8_gemm_blocker(meta(m, k, dtype=F8), None, meta(n, k, dtype=F8), None)


def grouped(m, groups):
    x = meta(m, groups * 4096, dtype=F8)
    return x, None, meta(groups * 1024, 4096, dtype=F8), meta(groups, 1024, 128, dtype=U8)


def postmix(m, k, routed=False):
    return gemm.mxfp8_postmix_gemm_blocker(meta(m, k, dtype=F8), None, meta(5120, k, dtype=F8), None, None, None, None,
                                           routed=meta(m, 5120) if routed else None)


def ep(top_k, experts_per_rank, max_tokens):
    return moe.expert_parallel_blocker(0, 8, None, None, hidden=5120, inter=2304, top_k=top_k,
                                       experts_per_rank=experts_per_rank, max_tokens=max_tokens)


class Stub(SimpleNamespace):
    """A stand-in shape package: every function records its call and accepts the inputs."""

    def __getattr__(self, name):
        if name.startswith("supports") or name in ("serves",):
            return lambda *a, **k: True
        if name == "blocker":
            return lambda *a, **k: None

        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return name

        return call


@pytest.fixture
def stub(monkeypatch):
    """Every registry's packages replaced by one ``Stub`` (keys unchanged)."""
    s = Stub(calls=[], MAX_ROWS=768, MAX_M=1024, host=SimpleNamespace(NE_MAX=63, MAX_TOKENS=1024),
             kernel=SimpleNamespace(MAX_REQS=1024, SWIGLU=(), SWIGLU_PREQUANT=()))
    for routes in ROUTES.values():
        monkeypatch.setattr(routes, "package", lambda key, _r=routes: s if key in _r.hosts else Routes.package(_r, key))
    return s


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_every_route_names_a_package(name):
    routes = ROUTES[name]
    assert routes.shapes()
    for key, module in routes.hosts.items():
        assert importlib.util.find_spec(module) is not None, (name, key, module)
        assert routes.blocker(key) is None


def test_uncovered_keys_decline_with_a_reason():
    cases = [
        attention.sparse_mla_decode_blocker(meta(4, 128, 512), meta(8, 64, 512)),
        attention.rope_fp8_kv_insert_blocker(meta(4, 64, 576), None, None, meta(8, 64, 576), None, None,
                                             meta(16, 64, dtype=torch.float32)),
        attention.mxfp8_q_rope_fp8_kv_insert_blocker(meta(4, 1280, dtype=F8), meta(32, 40, dtype=U8), None, None, None,
                                                     meta(4, 64, 576, dtype=F8), None, None, None,
                                                     meta(16, 64, dtype=torch.float32)),
        attention.compressor_insert_blocker(meta(4, 1024, dtype=torch.float32), *[None] * 7, meta(8, 64, 448), None,
                                            meta(16, 64), None, meta(128, 448), None, None, meta(8, 4352), None,
                                            meta(16, 64), 2),
        indexer.prepare_mxfp4_indexer_topk(64, 128, 64, 4096, 1),
        indexer.prepare_mxfp4_indexer_topk(32, 128, 64, indexer.MXFP4_INDEXER_MAX_ENTRIES + 1, 1),
        indexer.q_rope_mxfp4_quant_blocker(meta(4, 64, 128), None, meta(16, 64)),
        moe.router_topk_blocker(meta(4, 7168), meta(256, dtype=torch.float32), 8),
        moe.prepare_mxfp4_expert_weights(meta(32, 4096, 3584, dtype=U8), None, None, None, 8, tokens=16),
        moe.expert_parallel_blocker(0, 4, None, None, hidden=5120, inter=2304, top_k=6, experts_per_rank=96,
                                    max_tokens=16),
        norm.rmsnorm_mxfp8_blocker(meta(4, 7168), meta(7168)),
        norm.rmsnorm_dual_mxfp8_blocker(meta(4, 1536), meta(4, 512)),
        norm.mhc_post_pre_rmsnorm_blocker(meta(4, 4, 7168)),
        norm.mhc_post_collapse_rmsnorm_blocker(meta(4, 2, 5120)),
        norm.mhc_gate_finish_blocker(meta(4, 64, 32, dtype=torch.float32), meta(4, 7168)),
        activation.clamp_silu_mul_mxfp8_blocker(meta(4, 2 * 1536)),
        sampling.markov_chain_blocker(None, meta(200064, 256), None, None, None, meta(4, 5, dtype=torch.int64)),
        sampling.rejection_sample_blocker(None, meta(4, 3, 129280), None, None, meta(4), None, None),
        engram.ngram_rows_blocker(None, None, meta(2, 24, dtype=torch.int64), None, None, None, [[0] * 4] * 2, None),
        engram.gated_post_blocker(meta(4, 4, 7168), meta(4, 5 * 7168)),
        gemm.mxfp8_gate_up_swiglu_mxfp8_blocker(meta(16, 6144), meta(6144, 6144, dtype=F8), None),
        postmix(16, 8192, routed=True),
        gemm.mxfp8_grouped_gemm_blocker(*grouped(16, 4)),
        gemm.bf16_gemm_weight_blocker(meta(100000, 6144)),
        gemm.bf16_gemm_f32_bf16_blocker(meta(4, 7168), meta(1056, 7168), None, meta(4, 32)),
        linear(16, 999, 5120),
        attention.bf16_qkv_norm_rope_insert_blocker(meta(4, 8192), meta(1536, 8192), meta(4, 1536),
                                                    meta(4, dtype=torch.int64), meta(4, dtype=torch.int64), None,
                                                    meta(128, dtype=torch.float32), meta(128, dtype=torch.float32),
                                                    1e-12, meta(8, 32, 1, 128), meta(8, 32, 1, 128),
                                                    meta(1, dtype=torch.float32), meta(1, dtype=torch.float32),
                                                    sliding=True),
        attention.fp8kv_prefill_blocker(meta(16, 8, 64), meta(4, 1, 32, 128, dtype=F8), meta(1, 4, dtype=torch.int32),
                                        meta(2, dtype=torch.int32), meta(1, dtype=torch.int32), 16, 16,
                                        meta(16, 8, 64)),
        attention.verify_fp8kv_blocker(meta(16, 8, 64), meta(4, 1, 32, 128, dtype=F8), None, None, 2, 1.0, None, None,
                                       meta(16, 8, 64)),
        attention.swa_decode_bf16kv_blocker(meta(16, 8, 64), meta(4, 1, 32, 128), None, None, None, 2, 1.0, 128, True),
        moe.expert_routing_blocker(meta(4, 7168), meta(256, 7168), meta(256, dtype=torch.float32), 8),
        sampling.markov_chain_blocker(None, meta(262144, 256), None, None, None, meta(4, 7, dtype=torch.int64)),
        moe.relu2_gemm1_mxfp8_blocker(meta(4, 8192, dtype=F8), meta(4, 256, dtype=U8), meta(256, 768, 4096, dtype=U8),
                                      meta(256 * 768 * 256, dtype=U8), meta(4, 8, dtype=torch.int32)),
        moe.relu2_gemm2_mxfp8_blocker(meta(32, 4096, dtype=U8), meta(32, 128, dtype=U8), meta(256, 768, 2048, dtype=U8),
                                      meta(256 * 768 * 128, dtype=U8), meta(4, 8, dtype=torch.int32)),
    ]
    for i, reason in enumerate(cases):
        assert isinstance(reason, str) and reason, i


def test_limits_decline(stub):
    assert "rows" in postmix(769, 8192)
    assert "rows" in gemm.mxfp8_grouped_gemm_blocker(*grouped(1025, 8))
    assert "tokens" in moe.prepare_mxfp4_expert_weights(meta(48, 4608, 2560, dtype=U8), None, None, None, 6,
                                                        tokens=1025)
    assert "experts" in ep(6, 64, 16)
    assert "rows" in norm.mhc_post_pre_rmsnorm_blocker(meta(norm.MHC_MAX_ROWS + 1, 4, 5120))
    # no post-mix with a carried pre gate: declined above 384 rows (#77), also for aux_mean; the post-mix serves on
    pre = meta(385, 4, dtype=torch.float32)
    assert "#77" in norm.mhc_post_pre_rmsnorm_blocker(meta(385, 4, 5120), pre_mix=pre, aux_mean=True)
    assert norm.mhc_post_pre_rmsnorm_blocker(meta(384, 4, 5120), pre_mix=meta(384, 4, dtype=torch.float32),
                                             aux_mean=True) is None
    assert norm.mhc_post_pre_rmsnorm_blocker(meta(385, 4, 5120), pre_mix=pre, sublayer_out=meta(385, 5120),
                                             aux_mean=True) is None
    assert norm.mhc_post_pre_rmsnorm_blocker(meta(385, 4, 5120), aux_mean=True) is None  # no pre_mix: collapse stream 0
    assert "requests" in sampling.rejection_sample_blocker(None, meta(1025, 5, 129280), None, None, meta(1025), None,
                                                           None)
    assert "rows" in sampling.markov_chain_blocker(None, meta(262144, 256), None, None, None,
                                                   meta(17, 6, dtype=torch.int64))
    assert sampling.markov_chain_blocker(None, meta(262144, 256), None, None, None,
                                         meta(16, 8, dtype=torch.int64)) is None
    assert "rows" in moe.expert_routing_blocker(meta(512, 8192), meta(256, 8192), meta(256, dtype=torch.float32), 8)
    assert ep(6, 48, 1024) is None
    assert ep(3, 16, 1024) is None
    assert postmix(192, 2304, routed=True) is None
    for rows, served in ((1023, False), (1024, True), (16384, True), (16385, False)):
        reason = moe.relu2_gemm1_mxfp8_blocker(meta(rows, 8192, dtype=F8), meta(rows, 256, dtype=U8),
                                               meta(256, 512, 4096, dtype=U8), meta(256 * 512 * 256, dtype=U8),
                                               meta(rows, 8, dtype=torch.int32))
        assert (reason is None) == served, (rows, reason)
    ids = meta(1024, 8, dtype=torch.int32)
    assert "no experts" in moe.relu2_gemm1_mxfp8_blocker(meta(1024, 8192, dtype=F8), meta(1024, 256, dtype=U8),
                                                         meta(0, 512, 4096, dtype=U8), meta(0, dtype=U8), ids)
    assert "no experts" in moe.relu2_gemm2_mxfp8_blocker(meta(8192, 4096, dtype=U8), meta(8192, 128, dtype=U8),
                                                         meta(0, 1024, 2048, dtype=U8), meta(0, dtype=U8), ids)
    w2, w2s = meta(256, 1024, 2048, dtype=U8), meta(256 * 1024 * 128, dtype=U8)
    for rows, served in ((1023, False), (1024, True), (16384, True), (16385, False)):
        reason = moe.relu2_gemm2_mxfp8_blocker(meta(rows * 8, 4096, dtype=U8), meta(rows * 8, 128, dtype=U8), w2, w2s,
                                               meta(rows, 8, dtype=torch.int32))
        assert (reason is None) == served, (rows, reason)
    tpf = dict(hidden=8192, inter=4096, top_k=8)
    for world, rows, served in ((8, 1, True), (8, 56, True), (8, 57, False), (4, 20, False), (4, 21, True),
                                (4, 56, True), (2, 21, False)):
        reason = moe.relu2_norm_tensor_parallel_blocker(0, world, None, None, rows=rows, **tpf)
        assert (reason is None) == served, (world, rows, reason)
    # an all-gather's K blocks: views of slots holding more rows, the same rows apart for codes and scales
    codes, scales = meta(8, 10000, 512, dtype=U8)[:, 100:8292], meta(8, 10000, 16, dtype=U8)[:, 100:8292]
    assert moe.relu2_gemm2_mxfp8_blocker(codes, scales, w2, w2s, ids) is None
    assert "apart" in moe.relu2_gemm2_mxfp8_blocker(codes, meta(8, 9000, 16, dtype=U8)[:, :8192], w2, w2s, ids)
    assert "512" in moe.relu2_gemm2_mxfp8_blocker(meta(16, 8192, 256, dtype=U8), meta(16, 8192, 8, dtype=U8), w2, w2s,
                                                  ids)
    # K blocks spanning 2 GiB from the first route's row: past the kernel's 32-bit buffer offsets
    far = (meta(8, 600000, 512, dtype=U8)[:, :8192], meta(8, 600000, 16, dtype=U8)[:, :8192])
    assert "2 GiB" in moe.relu2_gemm2_mxfp8_blocker(*far, w2, w2s, ids)


def test_mxfp8_q_rope_fp8_kv_insert_rows_and_scale_layout(stub):
    def blocker(m, scale_rows=None):
        return attention.mxfp8_q_rope_fp8_kv_insert_blocker(
            meta(m, 1280, dtype=F8), meta(scale_rows or (m + 31) // 32 * 32, 40, dtype=U8), None, None, None,
            meta(m, 64, 512, dtype=F8), None, None, None, meta(16, 64, dtype=torch.float32))

    assert [m for m in (1, 79, 80, 256, 257, 287, 288, 666, 1024, 1025) if blocker(m) is None] == [80, 256, 288, 666,
                                                                                                   1024]
    assert "shuffled" in blocker(666, scale_rows=666)
    attention.mxfp8_q_rope_fp8_kv_insert(meta(612, 1280, dtype=F8), meta(640, 40, dtype=U8), 1, 2, 3,
                                         meta(612, 64, 512, dtype=F8), 4, 5, 6, meta(16, 64, dtype=torch.float32), 7, 8)
    assert [c[0] for c in stub.calls] == ["mxfp8_q_rope_fp8_kv_insert"]


def test_entries_route_to_the_shape_package(stub):
    f32, i64 = torch.float32, torch.int64
    q = meta(16, 64, 512, dtype=torch.float8_e4m3fn)
    attention.sparse_mla_decode(q, meta(8, 64, 512, dtype=torch.float8_e4m3fn), *range(13), extra=3)
    attention.rope_fp8_kv_insert(meta(16, 64, 512), 1, 2, meta(8, 64, 512), 3, 4, meta(32, 64, dtype=f32), 5, 6)
    cs = meta(32, 64, dtype=f32)
    attention.compressor_insert(meta(16, 1024, dtype=f32), 1, 2, 3, 4, 5, 6, 1e-6, meta(8, 64, 512), 7, cs, 8,
                                meta(128, 512), 9, 1e-6, meta(8, 4352, dtype=torch.uint8), 10, cs, 2)
    indexer.mxfp4_indexer_topk(meta(16, 32, 64, dtype=torch.uint8), 1, 2, 3, 4, 5, 6, next_n=1, max_ctx=4096)
    indexer.q_rope_mxfp4_quant(meta(16, 32, 128), 1, meta(32, 64, dtype=f32), 2, 1.0)
    moe.router_topk(meta(16, 5120), 1, meta(384, dtype=f32), 6)
    moe.router_topk(meta(16, 5120), 1, meta(128, dtype=f32), 3, weight_shuffled=True)
    norm.rmsnorm_mxfp8(meta(16, 5120), meta(5120), 1e-6)
    norm.rmsnorm_dual_mxfp8(meta(16, 1280), meta(16, 512), 1, 2, 1e-6)
    norm.mhc_post_pre_rmsnorm(meta(16, 4, 5120), 1, 2, 3, 4, quant=True)
    norm.mhc_post_collapse_rmsnorm(meta(16, 4, 5120), 1, 2, eps=1e-6)
    norm.mhc_gate_finish(meta(16, 64, 32, dtype=f32), meta(16, 5120), 1, 2, 3)
    activation.clamp_silu_mul_mxfp8(meta(16, 4608))
    sampling.markov_chain(1, meta(129280, 256), 2, 3, 4, meta(16, 5, dtype=i64), 5, 6, 7, 8, 9)
    sampling.rejection_sample(1, meta(16, 5, 129280), 2, 3, meta(16, dtype=torch.int32), 4, 5)
    engram.gated_post(meta(16, 4, 5120), meta(16, 5 * 5120), 1, 2)
    codes = meta(16, 8192, dtype=torch.float8_e4m3fn)
    gemm.mxfp8_postmix_gemm(codes, 1, meta(5120, 8192), 2, 3, 4, 5)
    gemm.mxfp8_postmix_gemm(meta(16, 2304), 1, meta(5120, 2304), 2, 3, 4, 5, routed=6)
    gemm.mxfp8_grouped_gemm_mxfp8(meta(16, 8 * 4096), 1, meta(8192, 4096), meta(8, 32, 128))
    gemm.bf16_gemm(meta(16, 5120), meta(129280, 5120))
    gemm.bf16_gemm_f32_bf16(meta(16, 5120), meta(1056, 5120), 1, meta(16, 32, dtype=torch.bfloat16))
    attention.bf16_qkv_norm_rope_insert(meta(16, 8192), meta(1280, 8192), *range(11), sliding=True)
    gemm.bf16_gemm(meta(16, 8192), meta(32768, 8192))
    sampling.markov_chain(1, meta(262144, 256), 2, 3, 4, meta(16, 6, dtype=i64), 5, 6, 7, 8, 9)
    sampling.markov_chain(1, meta(262144, 256), 2, 3, 4, meta(16, 8, dtype=i64), 5, 6, 7, 8, 9)
    attention.fp8kv_prefill(meta(16, 8, 128), meta(4, 1, 32, 256, dtype=F8), *range(10))
    attention.fp8kv_prefill(meta(16, 8, 128, dtype=F8), meta(4, 1, 32, 256, dtype=F8), *range(10))
    moe.expert_routing(meta(16, 8192), meta(256, 8192), meta(256, dtype=f32), 8)
    attention.verify_fp8kv(meta(16, 8, 128), meta(4, 1, 32, 256, dtype=F8), *range(7))
    attention.swa_decode_bf16kv(meta(16, 8, 128), meta(4, 1, 32, 256), *range(7))
    moe.relu2_gemm1_mxfp8(meta(16, 8192, dtype=F8), 1, meta(256, 512, 4096, dtype=U8), 2, meta(16, 8, dtype=torch.int32))
    moe.relu2_gemm2_mxfp8(meta(128, 4096, dtype=U8), 1, meta(256, 1024, 2048, dtype=U8), 2,
                          meta(16, 8, dtype=torch.int32))
    called = [name for name, _, _ in stub.calls]
    assert called == [
        "sparse_mla_decode", "rope_fp8_kv_insert", "compressor_insert", "indexer_topk", "q_rope_mxfp4_quant",
        "router_topk", "router_topk", "rmsnorm_mxfp8", "rmsnorm_dual_mxfp8", "mhc_post_pre_rmsnorm",
        "mhc_post_collapse_rmsnorm", "mhc_gate_finish", "clamp_silu_mul_mxfp8", "markov_chain", "rejection_sample",
        "gated_post", "postmix_gemm", "postmix_gemm", "grouped_gemm_mxfp8", "bf16_gemm_n129280_k5120", "gemm",
        "qkv_norm_rope_insert", "bf16_gemm_n32768_k8192", "markov_chain", "markov_chain", "fp8kv_prefill",
        "fp8kv_prefill", "router_sigmoid_bias_top8_e256_h8192", "verify_fp8kv", "swa_decode_bf16kv",
        "relu2_gemm1_mxfp8", "relu2_gemm2_mxfp8",
    ]  # fmt: skip
    # the routed add goes in the package's argument order (residual, routed, post_mix, comb_mix)
    assert stub.calls[17][1][4:8] == (3, 6, 4, 5)
    assert stub.calls[6][2] == {"weight_shuffled": True}


def test_uncovered_call_raises_the_reason():
    with pytest.raises(ValueError, match="no kernel for"):
        norm.rmsnorm_mxfp8(meta(4, 7168), meta(7168), 1e-6)
    with pytest.raises(ValueError, match="no kernel for"):
        attention.verify_fp8kv(meta(16, 8, 64), meta(4, 1, 32, 128, dtype=F8), *range(7))


def test_mxfp8_linear_registry_covers_the_new_shapes():
    for shape in ((1792, 5120), (32768, 1280), (4096, 1280), (4608, 5120), (5120, 2304), (5120, 8192),
                  (5120, 15360), (25600, 6144)):  # fmt: skip
        assert shape in G._ROUTES.hosts and shape in G.tuned_shapes(torch.bfloat16), shape
    assert linear(16, 1792, 5120) is None
    assert codes(32, 4096, 1280) is None
    assert codes(16, 4096, 1280) is not None
    assert codes(16, 5120, 2304) is None
    assert codes(848, 32768, 1280) is None
    assert codes(768, 32768, 1280) is not None
    assert codes(1025, 32768, 1280) is not None
    assert linear(1024, 5120, 8192) is None
    assert linear(16, 5120, 15360) is not None and linear(640, 5120, 15360) is None
    assert linear(16, 1792, 5120, torch.float16) is not None
    assert linear(16, 2560, 6144) is None
