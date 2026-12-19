# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``qkv_norm_rope_insert`` against its contract (``reference.py``) and the served chain (vLLM's bf16 GEMM,
``fused_qk_norm_rope`` and ``reshape_and_cache_flash``) at the decode row counts (k = 6 / 8 speculative steps, CUDA
graph padding rows, tier boundaries), sliding (RoPE, bf16 cache) and global (no RoPE, e4m3 cache) layers; padded slot
mappings and skipped slots; cache bytes outside the written slots; graph replay with poisoned outputs; determinism;
nothing compiles after the warm-up. One graph switches between the distributed and last-arriver tiers on one workspace
without a sync, and every counter is zero afterwards; every wait for the GPU fails after a timeout instead of hanging (a
cross-workgroup wait that never releases)."""

import time

import pytest
import torch
from amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128 import (
    host,
    pack_weight,
    qkv_norm_rope_insert,
    qkv_norm_rope_insert_reference,
)
from amd_kernels.attention.bf16_qkv_norm_rope_insert_n1280_k8192_d128.kernel import DUMMY_OFF

D = 128
ROWS = (1, 7, 9, 14, 16, 21, 28, 35, 56, 63, 72, 81, 96, 112, 128, 144, 160, 192, 193, 207, 224, 256, 288, 297, 320,
        336, 369, 384, 432, 441, 448, 449, 480, 512)
BS, NB = 32, 1024


def sync(timeout=60.0):
    """``torch.cuda.synchronize`` that fails after ``timeout`` seconds instead of hanging."""
    done = torch.cuda.Event()
    done.record()
    t0 = time.monotonic()
    while not done.query():
        assert time.monotonic() - t0 < timeout, "the GPU did not finish (a cross-workgroup wait never released?)"
        time.sleep(1e-3)


def counters(x, stream=None):
    """The (M tile, head) counters of the workspace of ``stream`` (default: the current stream)."""
    stream = torch.cuda.current_stream() if stream is None else stream
    return host._WORKSPACE[(x.device, stream.cuda_stream)][1][:DUMMY_OFF // 4]


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950 with FlyDSL")


class Layer:
    def __init__(self, seed, sliding):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.sliding = sliding
        self.w = (torch.randn(1280, 8192, generator=g, device="cuda") * 0.02).bfloat16()
        self.wp = pack_weight(self.w)
        self.qw = torch.rand(D, generator=g, device="cuda") + 0.5
        self.kw = torch.rand(D, generator=g, device="cuda") + 0.5
        inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D))
        fr = torch.outer(torch.arange(1 << 19, device="cuda", dtype=torch.float32), inv)
        self.cs = torch.cat([fr.cos(), fr.sin()], -1).contiguous()
        self.ks = torch.tensor(0.75, device="cuda")
        self.vs = torch.tensor(1.25, device="cuda")

    def cache(self):
        dt = torch.bfloat16 if self.sliding else torch.uint8
        kv = torch.randint(0, 120, (NB, 1, BS, 2 * D), device="cuda").to(dt)
        return kv

    def views(self, kv):
        k, v = kv.transpose(1, 2).split(D, dim=-1)
        if not self.sliding:
            k, v = k.view(torch.float8_e4m3fn), v.view(torch.float8_e4m3fn)
        return k, v

    def inputs(self, m, seed, nslots=None):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = (torch.randn(m, 8192, generator=g, device="cuda") * 2).bfloat16()
        pos = torch.randint(0, 1 << 19, (m,), generator=g, device="cuda")
        n = m if nslots is None else nslots
        slots = torch.randperm(NB * BS, generator=g, device="cuda")[:n]
        slots[1::5] = -1
        return x, pos, slots

    def run(self, x, pos, slots, kv, out=None):
        k, v = self.views(kv)
        out = torch.empty(x.shape[0], 1280, device="cuda", dtype=torch.bfloat16) if out is None else out
        return qkv_norm_rope_insert(x, self.wp, out, pos, slots, self.cs, self.qw, self.kw, 1e-12, k, v, self.ks,
                                    self.vs, sliding=self.sliding)

    def ref(self, x, pos, slots, kv):
        k, v = self.views(kv)
        return qkv_norm_rope_insert_reference(x, self.w, pos, slots, self.cs, self.qw, self.kw, 1e-12, k, v, self.ks,
                                              self.vs, self.sliding)


def check_close(out, ref):
    o, r = out.float(), ref.float()
    tol = r.abs() * 2.0**-7 + 1e-5 * r.abs().amax(1, keepdim=True)
    assert ((o - r).abs() > tol).float().mean().item() <= 1e-3
    cos = torch.nn.functional.cosine_similarity(o.view(-1, 10, D).double(), r.view(-1, 10, D).double(), dim=-1)
    assert cos.min().item() >= 0.99999


def e4m3_line(codes):
    """e4m3 codes on a monotone integer line: adjacent values are one apart, and +0 and -0 coincide."""
    c = codes.view(torch.uint8).int()
    return torch.where(c >= 128, 128 - c, c)


def check_cache(a, b, sliding):
    if sliding:
        x, y = a.float(), b.float()
        assert ((x - y).abs() > y.abs() * 2.0**-7).float().mean().item() <= 1e-3
    else:
        # at most one e4m3 step apart
        x, y = e4m3_line(a), e4m3_line(b)
        assert ((x - y).abs() > 1).sum().item() == 0
        assert (a != b).float().mean().item() <= 1e-3


@pytest.fixture(scope="module", params=[True, False], ids=["sliding", "global"])
def layer(request):
    require_gfx950()
    return Layer(1 if request.param else 2, request.param)


@pytest.mark.parametrize("m", ROWS)
def test_contract(layer, m):
    x, pos, slots = layer.inputs(m, m)
    kv = layer.cache()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    sync()
    assert not counters(x).any()
    ref = layer.ref(x, pos, slots, kv_ref)
    check_close(out, ref)
    check_cache(kv, kv_ref, layer.sliding)
    kv2 = kv.clone()
    out2 = layer.run(x, pos, slots, kv2)
    sync()
    assert torch.equal(out, out2) and torch.equal(kv, kv2)


@pytest.mark.parametrize("m,nslots", [(16, 9), (72, 70), (288, 283), (7, 0), (207, 0), (432, 431), (480, 300)])
def test_padded_slots(layer, m, nslots):
    x, pos, slots = layer.inputs(m, m + 3, nslots)
    kv = layer.cache()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    sync()
    ref = layer.ref(x, pos, slots, kv_ref)
    check_close(out, ref)
    check_cache(kv, kv_ref, layer.sliding)


@pytest.mark.parametrize("m", (7, 56, 144, 288))
def test_served_chain(layer, m):
    """The served chain's GEMM rounds differently (its split-K / tile sums), so both are held against the contract:
    this kernel is no farther from the reference than the chain, and the two agree to cosine 0.9999 per head."""
    pytest.importorskip("vllm")
    import os

    os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
    from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

    x, pos, slots = layer.inputs(m, m + 11)
    kv = layer.cache()
    kv_chain = kv.clone()
    kv_ref = kv.clone()
    out = layer.run(x, pos, slots, kv)
    sync()
    ref = layer.ref(x, pos, slots, kv_ref)
    qkv = rocm_unquantized_gemm_impl(x, layer.w, None)
    torch.ops._C.fused_qk_norm_rope(qkv, 8, 1, 1, D, 1e-12, layer.qw, layer.kw,
                                    layer.cs if layer.sliding else None, False, pos if layer.sliding else None)
    k, v = layer.views(kv_chain)
    torch.ops._C_cache_ops.reshape_and_cache_flash(qkv[:, 1024:1152].view(m, 1, D), qkv[:, 1152:].view(m, 1, D),
                                                   k, v, slots, "auto" if layer.sliding else "fp8", layer.ks,
                                                   layer.vs)
    torch.cuda.synchronize()
    err = (out.float() - ref.float()).abs().mean().item()
    err_chain = (qkv.float() - ref.float()).abs().mean().item()
    assert err <= err_chain * 1.05 + 1e-6, (err, err_chain)
    cos = torch.nn.functional.cosine_similarity(out.float().view(-1, 10, D).double(),
                                                qkv.float().view(-1, 10, D).double(), dim=-1)
    assert cos.min().item() >= 0.9999
    if layer.sliding:
        a, b = kv.float(), kv_chain.float()
    else:
        a, b = kv.view(torch.float8_e4m3fn).float(), kv_chain.view(torch.float8_e4m3fn).float()
    assert torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item() >= 0.9999


def test_graph_replay(layer):
    sizes = (7, 72, 288)
    kv = layer.cache()
    bufs = {m: layer.inputs(m, 100 + m) + (torch.empty(m, 1280, device="cuda", dtype=torch.bfloat16),) for m in sizes}
    for m in sizes:
        x, pos, slots, out = bufs[m]
        layer.run(x, pos, slots, kv, out)
    graphs = {}
    for m in sizes:
        g = torch.cuda.CUDAGraph()
        x, pos, slots, out = bufs[m]
        with torch.cuda.graph(g):
            layer.run(x, pos, slots, kv, out)
        graphs[m] = g
    for it in range(3):
        for m in sizes:
            x, pos, slots, out = bufs[m]
            nx, npos, nslots = layer.inputs(m, 1000 * it + m)
            x.copy_(nx)
            pos.copy_(npos)
            slots.copy_(nslots)
            kv_ref = kv.clone()
            ref = layer.ref(x, pos, slots, kv_ref)
            out.fill_(float("nan"))
            graphs[m].replay()
            sync()
            check_close(out, ref)
            check_cache(kv, kv_ref, layer.sliding)


def test_warmup_no_compile_after():
    require_gfx950()
    from amd_kernels import warm_up
    from flydsl.compiler.jit_function import MlirCompiler

    lay = Layer(3, True)
    kv = lay.cache()
    warm_up.set_auto(True)
    try:
        x, pos, slots = lay.inputs(7, 1)
        lay.run(x, pos, slots, kv)
        orig = MlirCompiler.compile

        def unexpected(*a, **kw):
            raise AssertionError("compile after warm-up")

        MlirCompiler.compile = unexpected
        try:
            for m in ROWS:
                x, pos, slots = lay.inputs(m, m)
                lay.run(x, pos, slots, kv)
            sync()
        finally:
            MlirCompiler.compile = orig
    finally:
        warm_up.set_auto(False)



def test_graph_tier_switching(layer):
    """One graph on a side stream cycles the row count over distributed and last-arriver tiers on one workspace (two
    input sets alternating, separate outputs, each (rows, set) call twice), replayed twice before one sync: every output
    matches its reference and the first output of its (rows, set) bit for bit, and the counters are zero."""
    sizes = (207, 449, 441, 480, 512, 288, 193, 241)
    sets = {m: [layer.inputs(m, 900 + m), layer.inputs(m, 1900 + m)] for m in sizes}
    kv = layer.cache()
    refs = {m: [layer.ref(*sets[m][k], kv.clone()) for k in range(2)] for m in sizes}
    calls = [(m, (i + r) % 2) for r in range(4) for i, m in enumerate(sizes)]
    outs = [torch.full((m, 1280), float("nan"), device="cuda", dtype=torch.bfloat16) for m, _ in calls]
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for m in sizes:
            layer.run(*sets[m][0], kv)
    torch.cuda.current_stream().wait_stream(st)
    sync()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=st):
        for (m, k), out in zip(calls, outs):
            layer.run(*sets[m][k], kv, out)
    g.replay()
    g.replay()
    sync()
    assert not counters(sets[sizes[0]][0][0], st).any()
    first = {}
    for (m, k), out in zip(calls, outs):
        check_close(out, refs[m][k])
        assert torch.equal(out, first.setdefault((m, k), out)), (m, k)
