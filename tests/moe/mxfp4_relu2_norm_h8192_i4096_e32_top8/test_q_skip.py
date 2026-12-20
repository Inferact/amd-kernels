# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The sorted decode launch, whose GEMM2 skips the padding rows' activation bytes: outputs equal the fused slots path
bit for bit for every routed-row count of an expert's last block (0-31 mod 32), for w2 in both layouts."""
import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, host, mxfp4_experts, reference as ref

from .workload import EPS, make_experts, make_norm_scale, require_gfx950


@pytest.fixture(scope="module")
def experts():
    require_gfx950()
    raw = make_experts()
    return (ExpertWeights.from_row_major(*raw), ExpertWeights.from_row_major(*raw, w2_rows=True), make_norm_scale())


def edge_routes(n, seed):
    """Expert e gets 32 k + e routes (k from the seed; 32 if that is 0), at random (token, slot) places, so one call
    covers every routed-row count of a last block mod 32; the other routes are -1."""
    g = torch.Generator().manual_seed(seed)
    kmax = (n * ref.TOPK - sum(range(ref.E))) // (32 * ref.E)  # the most full blocks per expert that still fit
    ks = torch.randint(0, kmax + 1, (ref.E,), generator=g).tolist()
    counts = [32 * k + e or 32 for e, k in enumerate(ks)]
    assert sum(counts) <= n * ref.TOPK
    flat = torch.full((n * ref.TOPK,), -1, dtype=torch.int32)
    ex = torch.repeat_interleave(torch.arange(ref.E, dtype=torch.int32), torch.tensor(counts))
    flat[torch.randperm(flat.numel(), generator=g)[: ex.numel()]] = ex
    return flat.view(n, ref.TOPK).cuda(), (torch.rand((n, ref.TOPK), generator=g) * 2).cuda()


@pytest.mark.parametrize("n,seed", [(288, 1), (448, 2)])
@torch.inference_mode()
def test_q_skip_equals_slots_at_mask_edges(experts, n, seed):
    shuffled, rows, ns = experts
    ids, wt = edge_routes(n, seed)
    g = torch.Generator(device="cuda").manual_seed(n)
    xc, xs = ref.quantize_mxfp8(torch.randn((n, ref.H), device="cuda", generator=g).bfloat16())
    assert host._use_sorted_decode(n, ref.E, ids.device)
    want = host.combine_slots(mxfp4_experts(xc, xs, shuffled, wt, ids, ns, EPS, return_slots=True), ids, wt, ns, EPS)
    for w in (shuffled, rows):
        got = mxfp4_experts(xc, xs, w, wt, ids, ns, EPS)
        assert torch.equal(got, want)
        assert not host.prefill_ready_counters(ids.device, host.SORTED_DECODE_CONFIG[0]).any()
