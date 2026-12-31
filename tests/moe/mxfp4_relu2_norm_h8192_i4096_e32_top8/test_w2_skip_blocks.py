# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The row skip where the live rows of w2 differ between the two 16-row halves of a block, between the blocks of an
expert and between experts: every token excites one feature (a K range of the input) and every w1 row reads one. The
row layout's outputs equal the normal layout's."""

import pytest
import torch
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import ExpertWeights, mxfp4_experts
from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8.reference import E, H, I, TOPK

from .test_q_skip import edge_routes
from .workload import EPS, make_experts, make_norm_scale, require_gfx950

FEATURES = 16
CHUNK = 128  # tokens a routing workgroup sorts: an expert's rows are ordered by chunk


@pytest.fixture(scope="module")
def layouts():
    require_gfx950()
    w1, s1, w2, s2 = make_experts(seed=5)
    g = torch.Generator(device="cuda").manual_seed(6)
    feature = torch.randint(0, FEATURES, (E, I), device="cuda", generator=g)
    span = H // 2 // FEATURES  # bytes of w1's packed K codes one feature owns
    byte = torch.arange(H // 2, device="cuda") // span
    for e in range(E):
        w1[e][byte[None] != feature[e][:, None]] = 0
    raw = (w1, s1, w2, s2)
    return ExpertWeights.from_row_major(*raw), ExpertWeights.from_row_major(*raw, w2_rows=True), make_norm_scale()


def tokens_of(feature):
    """bf16 rows whose only nonzero columns are their feature's."""
    g = torch.Generator(device="cuda").manual_seed(len(feature))
    x = torch.randn((len(feature), H), device="cuda", generator=g)
    k = torch.arange(H, device="cuda") // (H // FEATURES)
    return torch.where(k[None] == torch.as_tensor(feature, device="cuda")[:, None], x, 0.0).bfloat16()


def half_block_routes(n):
    """Four routes a token, 16 of every expert in a full chunk: with one feature a chunk, rows 0-15 and 16-31 of an
    expert's first block and its next block see different features."""
    t = torch.arange(n)[:, None]
    ids = torch.full((n, TOPK), -1, dtype=torch.int32)
    ids[:, :4] = ((t % CHUNK * 4 + torch.arange(4)) % E).int()
    return ids.cuda(), torch.rand((n, TOPK), generator=torch.Generator().manual_seed(n)).cuda() + 0.1


def check(layouts, x, ids, wt):
    normal, rows, ns = layouts
    want = mxfp4_experts(x, None, normal, wt, ids, ns, EPS)
    got = mxfp4_experts(x, None, rows, wt, ids, ns, EPS)
    assert torch.equal(got.float(), want.float()), (got.float() - want.float()).abs().max()
    return want


@pytest.mark.parametrize("n", [144, 200, 257, 288, 300, 384, 432, 448, 576])
@torch.inference_mode()
def test_live_rows_differ_between_half_blocks(layouts, n):
    ids, wt = half_block_routes(n)
    want = check(layouts, tokens_of([(5 * (t // CHUNK) + 1) % FEATURES for t in range(n)]), ids, wt)
    assert want.float().abs().sum() > 0


@pytest.mark.parametrize("n,seed", [(160, 3), (288, 1), (448, 2), (576, 4)])
@torch.inference_mode()
def test_every_row_count_of_a_last_block(layouts, n, seed):
    ids, wt = edge_routes(n, seed)
    check(layouts, tokens_of([(7 * t) % FEATURES for t in range(n)]), ids, wt)


@torch.inference_mode()
def test_all_rows_dead(layouts):
    ids, wt = half_block_routes(300)
    check(layouts, torch.zeros((300, H), dtype=torch.bfloat16, device="cuda"), ids, wt)


@torch.inference_mode()
def test_graph_replay_with_changing_live_rows(layouts):
    """One graph, two inputs in turn through the same buffers: no mask of the call before is used."""
    normal, rows, ns = layouts
    n = 432
    ids, wt = half_block_routes(n)
    xs = [tokens_of([(5 * (t // CHUNK) + s) % FEATURES for t in range(n)]) for s in (1, 9)]
    want = [mxfp4_experts(x, None, normal, wt, ids, ns, EPS) for x in xs]
    x = xs[0].clone()
    mxfp4_experts(x, None, rows, wt, ids, ns, EPS)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = mxfp4_experts(x, None, rows, wt, ids, ns, EPS)
    for i in (0, 1, 0, 1, 1, 0):
        x.copy_(xs[i])
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.float(), want[i].float())
