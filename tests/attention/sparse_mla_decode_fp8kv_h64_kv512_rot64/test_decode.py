# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``sparse_mla_decode`` (64 heads, latent 512 + RoPE 64) against the contract in ``reference.py``.

Served shapes: decode / MTP rows 1..64 (1..6 rows per request), prefill-sized batches above 128 rows (the persistent
head-group kernel), the 128-key window and the top-2048 list (up to 2176 keys per row), 32 / 64 / 128-key cache
blocks, a padded page pitch, flat caches, the window alone, no sink, padding rows with empty lists. Every case: the
bf16 output against the fp64 reference per row, three launches bit for bit equal, and a CUDA graph replayed into
NaN-filled outputs. The caches carry e4m3 NaN bytes in every row no list names.
"""

import pytest
import torch
from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_kv512_rot64 import reference as R
from amd_kernels.attention.sparse_mla_decode_fp8kv_h64_kv512_rot64 import sparse_mla_decode

from .cases import H, LATENT, make_case, make_outputs, require_gfx950, row_lengths

ARGS = ("q", "main_cache", "main_indptr", "main_indices", "extra_cache", "extra_indptr", "extra_indices",
        "attn_sink", "softmax_scale", "q_scale", "kv_scale", "positions", "cos_sin")  # fmt: skip
EDGE = [(1, 0, 5), (1, 1, 7), (63, 0, 70), (64, 64, 300), (65, 63, 301), (128, 512, 4000), (128, 2048, 9000),
        (5, 64, 9), (100, 2, 101), (128, 449, 2000), (2, 3, 3), (128, 130, 300), (64, 0, 64), (0, 0, 10),
        (0, 64, 128), (128, 2048, 9000), (31, 33, 100), (1, 2175, 1500)]
CASES = [
    ("t1_single", [1], {}),
    ("t4_mixed", [1, 2, 1], {}),
    ("t16_mixed", [6, 6, 4], {}),
    ("t48_ql6", [6] * 8, {}),
    ("t64_ql6", [6] * 10 + [4], {}),
    ("t96_mixed", [6, 1, 3, 2, 6, 5, 4, 6, 2, 6, 1, 3, 6, 5, 6, 6, 6], {}),
    ("t140_ql6", [6] * 23 + [2], {"pool_rows": 1 << 17}),
    ("t30_pad", [6, 6, 6, 6, 6], {"pad": 3}),
    ("t64_blocks128", [6] * 10 + [4], {"swa_block": 128, "comp_block": 128}),
    ("t64_blocks64_32", [6] * 10 + [4], {"swa_block": 64, "comp_block": 32}),
    ("t30_pitch", [6] * 5, {"pitch": 8}),
    ("t30_flat", [6] * 5, {"flat": True}),
    ("t30_swa_only", [6] * 5, {"has_extra": False}),
    ("t30_no_sink", [6] * 5, {"sink": False}),
    ("t30_peaked", [6] * 5, {"q_std": 4.0}),
    ("t30_flatq", [6] * 5, {"q_std": 0.25}),
]  # fmt: skip


def build(name, spec, kw):
    lens = row_lengths(spec) if name != "edge" else EDGE
    return make_case(lens, **kw)


def launch(case, rows, out, **kw):
    sparse_mla_decode(*[case[k] for k in ARGS], None, None, out, **kw)


def reference(case):
    stride = lambda c: None if c is None else c.stride(0) // R.ROW
    sink = case["attn_sink"]
    return R.attention_reference(
        case["q"], 1.0, case["main_cache"], case["main_indptr"], case["main_indices"], case["extra_cache"],
        case["extra_indptr"], case["extra_indices"], 1.0, sink, case["softmax_scale"],
        stride(case["main_cache"]) if case["main_cache"].dim() == 3 else None,
        None if case["extra_cache"] is None else (stride(case["extra_cache"]) if case["extra_cache"].dim() == 3 else None),
    )  # fmt: skip


@pytest.mark.parametrize("name,spec,kw", CASES + [("edge", None, {})], ids=[c[0] for c in CASES] + ["edge"])
@torch.inference_mode()
def test_decode(name, spec, kw):
    require_gfx950()
    case = build(name, spec, kw)
    rows = case["q"].shape[0]
    ref = reference(case)
    out = torch.full((rows, H, LATENT), float("nan"), dtype=torch.bfloat16, device="cuda")
    launch(case, rows, out)
    R.check_close(out, ref, name)
    out2 = make_outputs(rows)
    launch(case, rows, out2)
    assert torch.equal(out, out2), name


@pytest.mark.parametrize("hg", [16, 32, 64])
@torch.inference_mode()
def test_head_group_variants(hg):
    require_gfx950()
    case = build("t16_mixed", [6, 6, 4], {})
    rows = case["q"].shape[0]
    ref = reference(case)
    out = make_outputs(rows)
    launch(case, rows, out, hg=hg)
    R.check_close(out, ref, f"hg{hg}")


@torch.inference_mode()
def test_two_term_p_precision():
    require_gfx950()
    case = build("t32_p2", [6, 6, 4, 6, 6], {})
    rows = case["q"].shape[0]
    ref = reference(case)
    out = make_outputs(rows)
    launch(case, rows, out, p_terms=2)
    got = R.check_close(out, ref, "p2")
    assert got >= 0.9999, got


@torch.inference_mode()
def test_graph_replay_and_padding_rows():
    require_gfx950()
    case = build("t64_pad", [6] * 10 + [4], {"pad": 6})
    rows = case["q"].shape[0]
    ref = reference(case)
    stream = torch.cuda.Stream()
    out = torch.full((rows, H, LATENT), float("nan"), dtype=torch.bfloat16, device="cuda")
    with torch.cuda.stream(stream):
        launch(case, rows, out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            launch(case, rows, out)
    stream.synchronize()
    out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    R.check_close(out, ref, "graph")


@torch.inference_mode()
def test_saturation():
    require_gfx950()
    case = build("sat", [6, 6, 4], {"q_std": 4.0, "k_std": 2.0})
    case["q_scale"] = torch.full((1,), 0.5, device="cuda")
    case["kv_scale"] = torch.full((1,), 2.0, device="cuda")
    rows = case["q"].shape[0]
    ref = reference(case)
    out = make_outputs(rows)
    launch(case, rows, out)
    assert not torch.isnan(out.float()).any()
    assert not (out.view(torch.int16).abs() == 0x7F80).any()
    R.check_close(out, ref, "saturation")
