# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the ReLU² MLP shard: tier choice, workspace, the two launches, warm-up."""
import torch
from amd_kernels import warm_up

from .kernel import CNT_STRIDE, compile_gemm
from .reference import HIDDEN, INTERS

NAME = "decoder/bf16_relu2_mlp_h8192"
MAX_ROWS = 288

# inter -> (rows up to, row tiles of 16, up (mb, g, s, w, depth), down (mb, g, s, w, depth)): row blocks, weight groups
# of 16 columns per workgroup, K split across workgroups, waves (K split inside the workgroup), K steps in flight;
# measured per phase by graph-replay sweeps over cold weights (benchmarks/decoder/bf16_relu2_mlp_h8192 times each tier)
TIERS = {
    1024: (
        (16, 1, (1, 2, 8, 4, 8), (1, 2, 1, 4, 4)),
        (32, 2, (2, 4, 8, 4, 8), (1, 2, 1, 4, 4)),
        (48, 3, (1, 2, 8, 4, 8), (1, 2, 1, 4, 4)),
        (64, 4, (2, 4, 8, 4, 4), (1, 2, 1, 4, 8)),
        (80, 5, (1, 2, 8, 4, 4), (1, 2, 1, 4, 4)),
        (112, 7, (1, 2, 8, 4, 4), (1, 2, 1, 4, 4)),
        (144, 9, (3, 4, 4, 4, 8), (1, 2, 1, 4, 4)),
        (224, 14, (2, 2, 4, 4, 4), (2, 4, 1, 4, 4)),
        (288, 18, (3, 4, 4, 4, 4), (2, 4, 1, 4, 4)),
    ),
    4096: (
        (16, 1, (1, 2, 4, 8, 8), (1, 1, 1, 4, 8)),
        (32, 2, (1, 4, 4, 8, 8), (1, 2, 1, 8, 8)),
        (48, 3, (1, 4, 4, 4, 8), (1, 2, 1, 8, 4)),
        (64, 4, (1, 4, 4, 8, 4), (1, 4, 2, 8, 4)),
        (80, 5, (1, 4, 4, 4, 4), (1, 2, 1, 8, 4)),
        (112, 7, (1, 4, 4, 4, 4), (1, 2, 1, 4, 4)),
        (144, 9, (1, 4, 4, 4, 4), (1, 2, 1, 4, 4)),
        (224, 14, (2, 4, 2, 4, 4), (2, 4, 1, 4, 4)),
        (288, 18, (2, 4, 2, 4, 4), (2, 4, 1, 4, 4)),
    ),
}
# shared expert with MXFP8 weights (W8A16): K steps per wave and depth multiples of 4
TIERS_FP8 = {
    1024: (
        (16, 1, (1, 2, 8, 4, 4), (1, 2, 1, 4, 4)),
        (32, 2, (2, 4, 8, 8, 4), (2, 4, 1, 8, 4)),
        (48, 3, (3, 8, 8, 8, 4), (1, 2, 1, 8, 4)),
        (64, 4, (2, 4, 8, 8, 4), (2, 4, 1, 8, 4)),
        (80, 5, (1, 2, 8, 8, 4), (1, 2, 1, 4, 4)),
        (112, 7, (1, 2, 8, 8, 4), (1, 2, 1, 4, 4)),
        (144, 9, (3, 4, 4, 8, 4), (1, 2, 1, 4, 4)),
        (224, 14, (2, 2, 4, 8, 4), (2, 4, 1, 4, 4)),
        (288, 18, (3, 4, 4, 4, 4), (2, 4, 1, 4, 4)),
    ),
}


def tier_for(inter: int, rows: int, fp8: bool = False) -> tuple:
    for tier in (TIERS_FP8 if fp8 else TIERS)[inter]:
        if rows <= tier[0]:
            return tier
    raise ValueError(f"at most {MAX_ROWS} rows")


def _plans(inter, tier):
    """((n, k, mt, mb, g, s, w, depth, src, epi) of up, of down)."""
    _, t, (mb1, g1, s1, w1, d1), (mb2, g2, s2, w2, d2) = tier
    return ((inter, HIDDEN, t // mb1, mb1, g1, s1, w1, d1, 0, 1), (HIDDEN, inter, t // mb2, mb2, g2, s2, w2, d2, 1, 2))


def _slab_tickets(plan):
    n, k, mt, mb, g, s, w, depth, src, epi = plan
    tiles = n // 16 // g * mb
    return (tiles * s * mt * g * 64 * 4 if s > 1 else 0), tiles


class Relu2MlpWorkspace:
    """Partial-sum slab, ticket counters and the packed intermediate of one stream and intermediate size (allocated
    once; graph safe)."""

    def __init__(self, inter: int, device, tiers=None, fp8: bool = False):
        assert inter in INTERS
        self.inter = inter
        self.fp8 = fp8
        slab = tickets = tiles = 0
        for tier in tiers or (TIERS_FP8 if fp8 else TIERS)[inter]:
            for plan in _plans(inter, tier):
                sl, tk = _slab_tickets(plan)
                slab, tickets = max(slab, sl), max(tickets, tk)
            tiles = max(tiles, tier[1])
        self.slab = torch.zeros(slab + 1024, dtype=torch.float32, device=device)
        self.cnt_up = torch.zeros(tickets * CNT_STRIDE, dtype=torch.int32, device=device)
        self.cnt_down = torch.zeros(tickets * CNT_STRIDE, dtype=torch.int32, device=device)
        self.act = torch.zeros(tiles, inter // 32, 64, 8, dtype=torch.bfloat16, device=device)


def _run(exe, *args):
    import flydsl.compiler as flyc

    cf = getattr(exe, "_cf", None)
    if cf is None:
        exe._cf = flyc.compile(exe, *args)
    else:
        cf(*args)


def _w(wp):
    """(codes or bf16 weight, scales) of a packed weight: a bf16 tensor or an MXFP8 (codes, scales) pair."""
    return (wp[0], wp[1], 1) if isinstance(wp, tuple) else (wp, wp, 0)


def up_relu2(ws, x, w1p, rows, tier):
    """The packed intermediate ``bf16(relu(bf16(x w1^T))^2)`` into ``ws.act``."""
    w, sc, wq = _w(w1p)
    exe = compile_gemm(*_plans(ws.inter, tier)[0], wq)
    _run(exe, x.data_ptr(), w.data_ptr(), sc.data_ptr(), ws.act.data_ptr(), ws.slab.data_ptr(), ws.cnt_up.data_ptr(),
         rows, torch.cuda.current_stream())


def down(ws, w2p, out, rows, tier):
    w, sc, wq = _w(w2p)
    exe = compile_gemm(*_plans(ws.inter, tier)[1], wq)
    _run(exe, ws.act.data_ptr(), w.data_ptr(), sc.data_ptr(), out.data_ptr(), ws.slab.data_ptr(),
         ws.cnt_down.data_ptr(), rows, torch.cuda.current_stream())


def _mode(ws, x, w1p, w2p, out=None):
    return (ws.inter, ws.fp8)


def _sizes(mode):
    return [tier[0] for tier in (TIERS_FP8 if mode[1] else TIERS)[mode[0]]]


def _inputs(mode, n, ws, x, w1p, w2p, out=None):
    return (ws, torch.zeros(n, HIDDEN, dtype=torch.bfloat16, device=x.device), w1p, w2p), {}


@warm_up.entry(NAME, mode=_mode, sizes=_sizes, inputs=_inputs)
def relu2_mlp(ws: Relu2MlpWorkspace, x: torch.Tensor, w1p: torch.Tensor, w2p: torch.Tensor,
              out: torch.Tensor | None = None) -> torch.Tensor:
    """This rank's partial ReLU² MLP output [rows, 8192] bf16 of the row-major bf16 rows ``x`` [rows, 8192] and the
    packed weights: ``pack_weight`` of up [I, 8192] and down [8192, I], or with an ``fp8`` workspace the
    ``pack_mxfp8_weight`` (codes, scales) pairs. 1 <= rows <= 288. Two launches, graph safe; one call in flight per
    workspace."""
    rows = x.shape[0]
    assert 1 <= rows <= MAX_ROWS and x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape[1] == HIDDEN
    if out is None:
        out = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device=x.device)
    assert out.shape == (rows, HIDDEN) and out.is_contiguous()
    assert isinstance(w1p, tuple) == ws.fp8 and isinstance(w2p, tuple) == ws.fp8
    tier = tier_for(ws.inter, rows, ws.fp8)
    up_relu2(ws, x, w1p, rows, tier)
    down(ws, w2p, out, rows, tier)
    return out


__all__ = ["Relu2MlpWorkspace", "relu2_mlp", "tier_for", "up_relu2", "down", "TIERS", "TIERS_FP8"]
