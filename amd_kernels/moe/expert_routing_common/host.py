# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Expert routing: the gate GEMM, sigmoid + bias top-k, one expert-parallel rank's expert sort and the MXFP8 rows its
routed experts take, routed by (hidden, experts, top_k) to the shape package (``_ROUTES``)."""

import torch

from amd_kernels.routes import Prepared, Routes, Rows, check, first, prepare

_ROUTES = Routes("expert_routing", {(8192, 256, 8): "amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192",
                                    (6144, 256, 8): "amd_kernels.moe.router_sigmoid_bias_top8_e256_h6144"},
                 ("hidden", "experts", "top_k"))
_OP = _ROUTES.op
# measured, graph replay, MI355X (benchmarks/moe/<package>/benchmark_router.py), by hidden size
ROWS = {8192: Rows((1, 448), (1025, 32768)), 6144: Rows((1, 64))}
ROWS_NO_SORT = {8192: Rows((1, 448)), 6144: Rows((1, 64))}  # the prefill pair without the sort is not measured


def _entry(key):
    """The shape package and its routing function, which has the package's name."""
    pkg = _ROUTES.package(key)
    return pkg, getattr(pkg, _ROUTES.hosts[key].rpartition(".")[2])


def _blocker(key, expert_offset: int, sort: bool) -> str | None:
    """Why no package serves ``key`` with these options, whatever the row count."""
    return first(
        _ROUTES.blocker(key),
        None if sort or key[0] in ROWS_NO_SORT else f"{_OP}: no kernel for {key} without the expert sort",
        None if key[0] != 6144 or expert_offset == 0 else
        f"{_OP}: the {key} kernel serves a rank that holds every expert",
    )


def _gate_blocker(weight, bias) -> str | None:
    """Why no package takes this gate, whatever its shape key."""
    return first(
        None if weight.dtype == torch.bfloat16 and weight.is_contiguous() else
        f"{_OP}: the gate weight must be bf16 and contiguous",
        None if bias is not None and bias.dtype == torch.float32 and bias.shape == weight.shape[:1]
        and bias.is_contiguous() and bias.device == weight.device else
        f"{_OP}: bias must be fp32 [{weight.shape[0]}], contiguous, on the gate's device",
    )


def expert_routing_shapes() -> frozenset:
    """(hidden, experts, top_k) keys."""
    return _ROUTES.shapes()


def expert_routing_blocker(x, weight, bias, top_k: int, routed_scaling_factor: float = 1.0, *, sort: bool = True,
                           expert_offset: int = 0, block_m: int | None = None, **kwargs) -> str | None:
    """None when a package routes ``x`` [rows, hidden] over the gate ``weight`` [experts, hidden] (the package's
    load-time layout) and the fp32 correction ``bias`` [experts] at this row count (keyword arguments as the call's)."""
    if x.dim() != 2 or weight.dim() != 2 or bias is None or bias.dim() != 1:
        return f"{_OP}: x must be [rows, hidden], weight [experts, hidden], bias [experts]"
    return first(
        _blocker((x.shape[1], weight.shape[0], top_k), expert_offset, sort),
        None if x.dtype == torch.bfloat16 and x.is_contiguous() else f"{_OP}: x must be bf16 and contiguous",
        None if block_m is None or (x.shape[1] == 6144 and block_m in (16, 32)) else
        f"{_OP}: no sort in {block_m}-row blocks for hidden {x.shape[1]}",
        _gate_blocker(weight, bias),
    ) or (ROWS if sort else ROWS_NO_SORT)[x.shape[1]].blocker(_OP, x.shape[0])


def expert_routing(x, weight, bias, top_k: int, routed_scaling_factor: float = 1.0, **kwargs):
    """The shape package's ``Routing`` (top-k, the rank's expert sort, MXFP8 rows); keyword arguments
    (``expert_offset``, ``out``, ``sort``: False leaves out the expert sort) as its entry."""
    check(expert_routing_blocker(x, weight, bias, top_k, routed_scaling_factor, **kwargs))
    return _entry((x.shape[1], weight.shape[0], top_k))[1](x, weight, bias, routed_scaling_factor, **kwargs)


class ExpertRouting(Prepared):
    """The routing bound to its shuffled gate, bias, the rank's first expert and whether it sorts:
    ``h(x, out=None)``."""

    op = _OP

    def __init__(self, pkg, route, weight, bias, top_k: int, routed_scaling_factor: float, expert_offset: int,
                 sort: bool = True):
        self.pkg, self.route, self.weight, self.bias, self.top_k = pkg, route, weight, bias, top_k
        self.scale, self.expert_offset, self.sort = routed_scaling_factor, expert_offset, sort

    def blocker(self, x, **kwargs) -> str | None:
        return expert_routing_blocker(x, self.weight, self.bias, self.top_k, self.scale, sort=self.sort,
                                      expert_offset=self.expert_offset)

    def __call__(self, x, out=None):
        return self.route(x, self.weight, self.bias, self.scale, expert_offset=self.expert_offset, out=out,
                          sort=self.sort)

    def make_out(self, rows: int):
        """Output buffers for ``rows`` rows (to pass as ``out`` under graph capture)."""
        return self.pkg.make_routing(rows, self.weight.device, sort=self.sort)


def prepare_expert_routing(weight, bias, top_k: int, routed_scaling_factor: float = 1.0, *, expert_offset: int = 0,
                           in_place: bool = False, sort: bool = True):  # fmt: skip
    """The routing with the gate in the package's layout (``in_place``: ``weight`` itself is permuted, a bit-exact
    layout no other op may read) and every row tier compiled, or the reason no package serves it. ``sort=False``: no
    expert sort in the routing, for callers whose experts sort the top-k themselves."""
    key = (weight.shape[1], weight.shape[0], top_k)

    def build():
        pkg, route = _entry(key)
        w = pkg.shuffle_weight_(weight) if in_place else pkg.shuffle_weight(weight)
        if isinstance(w, torch.Tensor) and w.device.type == "cuda":  # warm-up: every row tier compiles
            route(torch.zeros(1, key[0], dtype=torch.bfloat16, device=w.device), w, bias, routed_scaling_factor,
                  expert_offset=expert_offset, sort=sort)
        return ExpertRouting(pkg, route, w, bias, top_k, routed_scaling_factor, expert_offset, sort)

    return prepare(first(_blocker(key, expert_offset, sort), _gate_blocker(weight, bias)), build)
