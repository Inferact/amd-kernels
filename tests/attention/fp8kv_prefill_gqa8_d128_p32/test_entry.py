# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The ``fp8kv_prefill`` entry: routing by query dtype, blocker reasons (host only) and the routed call's bits."""

import pytest
import torch

from amd_kernels.attention import fp8kv_prefill, fp8kv_prefill_blocker, fp8kv_prefill_shapes

FP8 = torch.float8_e4m3fn


def _args(device, heads=8, page=32, qdtype=torch.bfloat16, kv_heads=1, q_descale="auto"):
    q = torch.zeros(64, heads, 128, dtype=torch.uint8, device=device).view(qdtype) if qdtype == FP8 else torch.zeros(
        64, heads, 128, dtype=qdtype, device=device)
    kv = torch.zeros(4, kv_heads, page, 256, dtype=torch.uint8, device=device)
    bt = torch.zeros(1, 4, dtype=torch.int32, device=device)
    cu = torch.tensor([0, 64], dtype=torch.int32, device=device)
    sl = torch.tensor([64], dtype=torch.int32, device=device)
    out = torch.empty(64, heads, 128, dtype=torch.bfloat16, device=device)
    one = torch.ones(1, device=device)
    qd = (one if qdtype == FP8 else None) if q_descale == "auto" else q_descale
    return q, kv, bt, cu, sl, 64, 64, out, qd, one, one, 128**-0.5


def test_shapes():
    assert {("bf16", 128, 8, 32), ("e4m3", 128, 8, 32)} <= fp8kv_prefill_shapes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for available()")
def test_blocker():
    assert fp8kv_prefill_blocker(*_args("cuda")) is None
    assert fp8kv_prefill_blocker(*_args("cuda", qdtype=FP8)) is None
    assert "heads_per_kv=16" in fp8kv_prefill_blocker(*_args("cuda", heads=16))
    assert "page_size=16" in fp8kv_prefill_blocker(*_args("cuda", page=16))
    assert "q_dtype=torch.float16" in fp8kv_prefill_blocker(*_args("cuda", qdtype=torch.float16))
    assert "q_descale" in fp8kv_prefill_blocker(*_args("cuda", q_descale=torch.ones(1, device="cuda")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gfx950")
@pytest.mark.parametrize("qdtype", [torch.bfloat16, FP8])
def test_entry_matches_package(qdtype):
    if qdtype == FP8:
        from amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32 import fp8kv_prefill as direct
    else:
        from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import fp8kv_prefill as direct

    args = list(_args("cuda", qdtype=qdtype))
    g = torch.Generator(device="cuda").manual_seed(0)
    args[0] = torch.randn(64, 8, 128, device="cuda", generator=g).to(qdtype)
    args[1] = torch.randn(4, 1, 32, 256, device="cuda", generator=g).to(FP8).view(torch.uint8)
    args[2] = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    a = fp8kv_prefill(*args).clone()
    args[7] = torch.empty_like(args[7])
    b = direct(*args)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for available()")
def test_blocker_new_kv():
    kn = torch.zeros(64, 1, 128, dtype=torch.bfloat16, device="cuda")
    assert fp8kv_prefill_blocker(*_args("cuda"), k_new=kn, v_new=kn) is None
    qkv = torch.zeros(64, 1280, dtype=torch.bfloat16, device="cuda")
    ks = qkv[:, 1024:1152].unsqueeze(1)
    assert fp8kv_prefill_blocker(*_args("cuda"), k_new=ks, v_new=qkv[:, 1152:].unsqueeze(1)) is None
    assert "go together" in fp8kv_prefill_blocker(*_args("cuda"), k_new=kn)
    assert "bf16 queries only" in fp8kv_prefill_blocker(*_args("cuda", qdtype=FP8), k_new=kn, v_new=kn)
    assert "k_new" in fp8kv_prefill_blocker(*_args("cuda"), k_new=kn.float(), v_new=kn)
    assert "v_new" in fp8kv_prefill_blocker(*_args("cuda"), k_new=kn, v_new=qkv[:, 1:129].unsqueeze(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gfx950")
def test_entry_matches_package_new_kv():
    from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import fp8kv_prefill as direct

    args = list(_args("cuda"))
    g = torch.Generator(device="cuda").manual_seed(0)
    args[0] = torch.randn(64, 8, 128, device="cuda", generator=g).to(torch.bfloat16)
    args[1] = torch.randn(4, 1, 32, 256, device="cuda", generator=g).to(FP8).view(torch.uint8)
    args[2] = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")
    kn = torch.randn(64, 1, 128, device="cuda", generator=g).to(torch.bfloat16)
    vn = torch.randn(64, 1, 128, device="cuda", generator=g).to(torch.bfloat16)
    a = fp8kv_prefill(*args, k_new=kn, v_new=vn).clone()
    args[7] = torch.empty_like(args[7])
    b = direct(*args, k_new=kn, v_new=vn)
    assert torch.equal(a, b)
    args[7] = torch.empty_like(args[7])
    assert not torch.equal(a, direct(*args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gfx950")
@pytest.mark.parametrize("qdtype", [torch.bfloat16, FP8])
def test_entry_matches_package_seq_lens_host(qdtype):
    """Host lengths go to the routed package; the entry returns its bits (bf16: launched per sequence)."""
    if qdtype == FP8:
        from amd_kernels.attention.fp8kv_prefill_gqa8_d128_p32 import fp8kv_prefill as direct
    else:
        from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import fp8kv_prefill as direct

    g = torch.Generator(device="cuda").manual_seed(1)
    lq, lkv = [1024, 32], [1024, 32 + 16000]  # a cold sequence and a short one over a long prefix
    pages = [-(-L // 32) for L in lkv]
    kv = torch.randn(sum(pages), 1, 32, 256, device="cuda", generator=g).to(FP8).view(torch.uint8)
    bt = torch.zeros(2, max(pages), dtype=torch.int32, device="cuda")
    bt[0, :pages[0]] = torch.arange(pages[0], dtype=torch.int32)
    bt[1, :pages[1]] = torch.arange(pages[0], pages[0] + pages[1], dtype=torch.int32)
    t = sum(lq)
    cu = torch.tensor([0, lq[0], t], dtype=torch.int32, device="cuda")
    sl = torch.tensor(lkv, dtype=torch.int32, device="cuda")
    q = torch.randn(t, 8, 128, device="cuda", generator=g).to(qdtype)
    one = torch.ones(1, device="cuda")
    args = [q, kv, bt, cu, sl, max(lq), max(lkv), torch.empty(t, 8, 128, dtype=torch.bfloat16, device="cuda"),
            one if qdtype == FP8 else None, one, one, 128**-0.5]
    kw = {}
    if qdtype == torch.bfloat16:
        kn = torch.randn(t, 1, 128, device="cuda", generator=g).to(torch.bfloat16)
        kw = dict(k_new=kn, v_new=kn.clone())
    assert fp8kv_prefill_blocker(*args, seq_lens_host=(lq, lkv), **kw) is None
    a = fp8kv_prefill(*args, seq_lens_host=(lq, lkv), **kw).clone()
    args[7] = torch.empty_like(args[7])
    assert torch.equal(a, direct(*args, seq_lens_host=(lq, lkv), **kw))
    if qdtype == torch.bfloat16:
        args[7] = torch.empty_like(args[7])
        assert not torch.equal(a, direct(*args, **kw))
