# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``kv_norm_rope_insert_multilayer`` against the contract in ``norm_rope_insert_d128_rot128/reference.py``.

Served shapes (README): the Ergo DSpark draft at TP8 (5 layers, 1 KV head of 128 a rank, bf16 caches): the context
rows of a decode step (requests x (k + 1), up to 288) and of a prefill chunk (up to 32768), and the token-sharded
prefill (8 heads a rank, ``NKV_SHARD``). Every case: every cache element against the reference, the elements the
kernel must not write unchanged, three launches equal bit for bit, and a CUDA graph replayed on refilled caches. With
vLLM importable, the cache bytes are also compared with vLLM's eager context store.
"""

import importlib.util

import pytest
import torch

from amd_kernels.attention.norm_rope_insert_d128_rot128 import (
    kv_norm_rope_insert_multilayer as ml_host,
)
from amd_kernels.attention.norm_rope_insert_d128_rot128.kv_norm_rope_insert_multilayer import (
    kv_norm_rope_insert_multilayer,
    supports_multilayer,
)
from amd_kernels.attention.norm_rope_insert_d128_rot128.reference import (
    D,
    check_cache,
    kv_norm_rope_insert_multilayer_reference,
)

EPS = 1e-12  # the draft's rms_norm_eps
CS_ROWS = 4096
LAYERS = 5


def require_gfx950():
    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("requires gfx950")


def rope_cache(gen, rows=CS_ROWS):
    ang = torch.rand((rows, D // 2), generator=gen, dtype=torch.float64) * 6.3
    return torch.cat([ang.cos(), ang.sin()], dim=1).bfloat16().cuda()


def graph_replay(fn, refill):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(2):
        refill()
        graph.replay()
        torch.cuda.synchronize()
        yield


def same(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def make_multilayer(n, page, nkv, layer_slots, gen, row_pad=0):
    n_pages = (2 * n + page - 1) // page + 2
    width = LAYERS * 2 * nkv * D
    kv = (torch.randn((n, width + row_pad), generator=gen) * 2).bfloat16().cuda()[:, :width]
    pos = torch.randint(0, CS_ROWS, (n,), generator=gen).cuda()
    weights = (1 + torch.randn((LAYERS, D), generator=gen) * 0.3).bfloat16().cuda()
    cs = rope_cache(gen)
    shared = torch.randperm(n_pages * page, generator=gen)[:n].cuda()
    shared[::7] = -1
    if layer_slots:
        slots = [torch.randperm(n_pages * page, generator=gen)[:n].cuda() for _ in range(LAYERS)]
        for s in slots:
            s[::5] = -1
    else:
        slots = [shared] * LAYERS
    caches0 = [(torch.randn((n_pages, nkv, page, 2 * D), generator=gen) * 3).bfloat16().cuda() for _ in range(LAYERS)]
    return kv, pos, weights, cs, caches0, slots


# (id, rows, page, kv heads, per-layer slots, rows with slots (None: all), padded row stride)
ML_CASES = [
    ("n1_p16", 1, 16, 1, False, None, 0),
    ("n7_p16", 7, 16, 1, False, None, 0),
    ("n56_p64", 56, 64, 1, False, None, 0),
    ("n72_p16_layer_slots", 72, 16, 1, True, None, 0),
    ("n288_p16", 288, 16, 1, False, 280, 0),
    ("n2048_p16", 2048, 16, 1, False, None, 0),
    ("n4100_p64_strided", 4100, 64, 1, False, None, 64),
    ("n32768_p16", 32768, 16, 1, False, None, 0),
    ("n4096_p16_shard8", 4096, 16, 8, False, None, 0),
    ("n100_p16_dummy", 100, 16, 1, False, 0, 0),
]


@pytest.mark.parametrize("name,n,page,nkv,layer_slots,n_insert,row_pad", ML_CASES, ids=[c[0] for c in ML_CASES])
@torch.inference_mode()
def test_kv_norm_rope_insert_multilayer(name, n, page, nkv, layer_slots, n_insert, row_pad):
    require_gfx950()
    gen = torch.Generator().manual_seed(n + page)
    kv, pos, weights, cs, caches0, slots = make_multilayer(n, page, nkv, layer_slots, gen, row_pad)
    assert supports_multilayer(caches0)
    refs = kv_norm_rope_insert_multilayer_reference(kv, pos, weights, cs, caches0, slots, eps=EPS, n_insert=n_insert)
    runs = [[c.clone() for c in caches0] for _ in range(3)]
    for caches in runs:
        kv_norm_rope_insert_multilayer(kv, pos, weights, cs, caches, slots, eps=EPS, n_insert=n_insert)
    torch.cuda.synchronize()
    fracs = [
        check_cache(got, ref, before, mask, f"{name} layer {i}")
        for i, (got, (ref, mask), before) in enumerate(zip(runs[0], refs, caches0))
    ]
    print(f"{name}: cache bit-equal (per layer) {', '.join(f'{f:.6f}' for f in fracs)}")
    for caches in runs[1:]:
        assert all(same(a, b) for a, b in zip(caches, runs[0])), name
    caches = runs[1]

    def run():
        kv_norm_rope_insert_multilayer(kv, pos, weights, cs, caches, slots, eps=EPS, n_insert=n_insert)

    def refill():
        for c, c0 in zip(caches, caches0):
            c.copy_(c0)

    for _ in graph_replay(run, refill):
        assert all(same(a, b) for a, b in zip(caches, runs[0])), name


@pytest.mark.parametrize("n", [72, 4096])
@torch.inference_mode()
def test_matches_vllm_context_store(n):
    """Cache bytes against vLLM's eager context store (permute copy, grouped ``rms_norm``, ``rotary_embedding``,
    ``triton_reshape_and_cache_flash`` per layer)."""
    require_gfx950()
    if importlib.util.find_spec("vllm") is None:
        pytest.skip("needs vLLM")
    from vllm import _custom_ops as ops
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    gen = torch.Generator().manual_seed(11)
    kv, pos, weights, cs, caches0, slots = make_multilayer(n, 16, 1, False, gen)
    ours = [c.clone() for c in caches0]
    kv_norm_rope_insert_multilayer(kv, pos, weights, cs, ours, slots, eps=EPS)
    stock = [c.clone() for c in caches0]
    all_kv = kv.view(n, LAYERS, 2, 1, D).permute(2, 1, 0, 3, 4).contiguous()
    all_k, all_v = all_kv[0], all_kv[1]
    k_n = torch.empty_like(all_k)
    ops.rms_norm(k_n, all_k, weights, EPS)
    ops.rotary_embedding(pos.repeat(LAYERS), k_n.view(LAYERS * n, -1), None, D, cs, True)
    one = torch.ones((), dtype=torch.float32, device="cuda")
    for i in range(LAYERS):
        kc, vc = stock[i].transpose(1, 2).split(D, dim=-1)
        triton_reshape_and_cache_flash(k_n[i], all_v[i], kc, vc, slots[0], "auto", one, one)
    torch.cuda.synchronize()
    eq = [(a.view(torch.int16) == b.view(torch.int16)).float().mean().item() for a, b in zip(ours, stock)]
    diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(ours, stock))
    print(f"n={n}: bit-equal vs vLLM per layer {', '.join(f'{e:.6f}' for e in eq)}, max abs diff {diff:.3g}")
    assert min(eq) >= 0.999


@torch.inference_mode()
def test_multilayer_first_call_in_capture():
    """A cache set's first call inside CUDA graph capture is refused; after an eager call the captured call replays
    it bit for bit."""
    require_gfx950()
    ml_host._tables.clear()
    gen = torch.Generator().manual_seed(4)
    kv, pos, weights, cs, caches0, slots = make_multilayer(40, 16, 1, False, gen)
    caches = [c.clone() for c in caches0]
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="inside CUDA graph capture"), torch.cuda.graph(graph):
        assert ml_host.capture_blocker(kv, caches) is not None
        kv_norm_rope_insert_multilayer(kv, pos, weights, cs, caches, slots, eps=EPS)
    kv_norm_rope_insert_multilayer(kv, pos, weights, cs, caches, slots, eps=EPS)
    eager = [c.clone() for c in caches]
    for c, c0 in zip(caches, caches0):
        c.copy_(c0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert ml_host.capture_blocker(kv, caches) is None
        kv_norm_rope_insert_multilayer(kv, pos, weights, cs, caches, slots, eps=EPS)
    graph.replay()
    torch.cuda.synchronize()
    assert all(same(a, b) for a, b in zip(caches, eager))
