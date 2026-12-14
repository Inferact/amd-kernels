# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""TP1 (64 q / 4 kv / 4 iq heads) tests for norm_rope_nvfp4_insert."""

import pytest
import torch

from amd_kernels.attention import norm_rope_nvfp4_insert_layer_blocker, qkv_norm_rope_nvfp4_insert
from amd_kernels.attention.norm_rope_nvfp4_insert_d128_rot64_p128 import reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs gfx950 GPU")


def test_tp1_layer_blocker():
    assert norm_rope_nvfp4_insert_layer_blocker(
        64, 4, 4, 64, head_dim=128, index_head_dim=128, block_size=128
    ) is None


@pytest.mark.parametrize("n", [4, 64, 1024, 4096])
def test_tp1_qkv_norm_rope_nvfp4_insert(n):
    nq, nkv, niq, d, rot, blk = 64, 4, 4, 128, 64, 128
    row = (nq + 2 * nkv + niq + 1) * d
    torch.manual_seed(n)
    qkv = torch.randn((n, row), dtype=torch.bfloat16, device="cuda") * 0.5
    q_nw = torch.randn(d, dtype=torch.bfloat16, device="cuda") * 0.2
    k_nw = torch.randn(d, dtype=torch.bfloat16, device="cuda") * 0.2
    iq_nw = torch.randn(d, dtype=torch.bfloat16, device="cuda") * 0.2
    ik_nw = torch.randn(d, dtype=torch.bfloat16, device="cuda") * 0.2
    cos_sin = torch.randn((8192, rot), dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(n, dtype=torch.int64, device="cuda")
    slots = torch.arange(n, dtype=torch.int64, device="cuda")
    pages = (n + blk - 1) // blk + 2
    kv_cache = torch.zeros((pages, 2 * nkv, blk, 72), dtype=torch.uint8, device="cuda")
    idx_cache = torch.zeros((pages, blk, 72), dtype=torch.uint8, device="cuda")
    k_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(1.0, dtype=torch.float32, device="cuda")

    q_out, iq_out = qkv_norm_rope_nvfp4_insert(
        qkv, q_nw, k_nw, iq_nw, ik_nw, cos_sin, pos, slots, slots,
        kv_cache, idx_cache, k_scale, v_scale,
        num_heads=nq, num_kv_heads=nkv, num_index_heads=niq, eps=1e-6,
    )
    kv_ref = torch.zeros_like(kv_cache)
    idx_ref = torch.zeros_like(idx_cache)
    q_ref = torch.empty_like(q_out)
    iq_ref = torch.empty_like(iq_out)
    ref.norm_rope_nvfp4_insert(
        qkv, q_nw, k_nw, iq_nw, ik_nw, cos_sin, pos, slots, slots,
        kv_ref, idx_ref, k_scale, v_scale, q_ref, iq_ref,
        num_heads=nq, num_kv_heads=nkv, num_index_heads=niq, eps=1e-6,
    )
    cos_q = torch.nn.functional.cosine_similarity(q_out.float().flatten(), q_ref.float().flatten(), dim=0).item()
    cos_iq = torch.nn.functional.cosine_similarity(iq_out.float().flatten(), iq_ref.float().flatten(), dim=0).item()
    assert cos_q > 0.9999, f"n={n} q cosine={cos_q}"
    assert cos_iq > 0.999, f"n={n} iq cosine={cos_iq}"
    assert torch.equal(kv_cache, kv_ref) or (kv_cache != kv_ref).float().mean().item() < 1e-3
