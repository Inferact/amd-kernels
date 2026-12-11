# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entry of the all-reduce + Ergo sublayer boundary, routed by (hidden, world size). The communicator is built per
key; the op is its method ``comm.allreduce_residual_norm(...)``, which ``allreduce_residual_norm_blocker`` checks
(``_ROWS``: the row counts where it beats the custom all-reduces and the separate boundary kernel)."""

import torch
import torch.distributed as dist

from amd_kernels import routes
from amd_kernels.routes import Routes, Rows, first, prepare

_NAMES = ("hidden", "world")
_HOST = "amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.host"
_ROUTES = Routes("allreduce_residual_norm", {(8192, 4): _HOST, (8192, 8): _HOST}, _NAMES)
_COMM = Routes("ergo_boundary_comm", _ROUTES.hosts, _NAMES)
_OP = _ROUTES.op
# (world, with the shared expert's partial): measured against AITER's custom all-reduce of each partial and the
# Triton boundary on MI350X (the package README)
_ROWS = {
    (8, True): Rows((1, 144)),
    (8, False): Rows((36, 72)),
    (4, True): Rows((18, 144)),
    (4, False): Rows((36, 72)),
}


def ergo_boundary_comm(rank, group, device, *, hidden):
    """The communicator of this rank (collective over ``group``; ``.close()`` after the work completes)."""
    return _COMM.package((hidden, dist.get_world_size(group))).ErgoBoundaryComm(rank, group, device)


def ergo_boundary_comm_blocker(rank, group, device, *, hidden) -> str | None:
    if not routes.available():
        return "ergo_boundary_comm: needs gfx950 with FlyDSL"
    return _COMM.blocker((hidden, dist.get_world_size(group)))


def prepare_ergo_boundary_comm(rank, group, device, *, hidden):
    """The communicator of this rank, or the reason none serves this key."""
    return prepare(ergo_boundary_comm_blocker(rank, group, device, hidden=hidden),
                   lambda: ergo_boundary_comm(rank, group, device, hidden=hidden))


def allreduce_residual_norm_shapes() -> frozenset:
    return _ROUTES.shapes()


def allreduce_residual_norm_blocker(comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight,
                                    eps, shared=None, shared_scale=None, residual_out=None,
                                    next_input=None) -> str | None:  # fmt: skip
    """None when ``comm.allreduce_residual_norm`` serves these arguments and beats the stock path, else why not."""
    if not routes.available():
        return f"{_OP}: needs gfx950 with FlyDSL"
    key = _ROUTES.owner(type(comm))
    if key is None:
        return f"{_OP}: no kernel for a {type(comm).__qualname__} (covered: {sorted(_ROUTES.hosts)})"
    if not comm.bufs:
        return f"{_OP}: communicator is closed"
    host = _ROUTES.package(key)
    h, dev, m = key[0], comm.device, partial.shape[0]
    tensors = [partial, residual] + ([shared] if shared is not None else [])
    return first(
        None if partial.ndim == 2 and partial.shape[1] == h else f"{_OP}: partial must be [rows, {h}]",
        None if 1 <= m <= host.MAX_ROWS else f"{_OP}: {m} rows (the kernel takes 1..{host.MAX_ROWS})",
        None if all(t.is_contiguous() and t.device == dev and tuple(t.shape) == (m, h) for t in tensors) else
        f"{_OP}: partials and residual must be contiguous [rows, {h}] on the communicator device",
        None if partial.dtype == torch.bfloat16 and residual.dtype == torch.float32
        and (shared is None or shared.dtype == torch.bfloat16) else
        f"{_OP}: partials bf16, residual fp32",
        None if shared is None or shared_scale is not None else f"{_OP}: a shared partial needs shared_scale",
        _ROWS[(comm.world, shared is not None)].blocker(_OP, m),
    )
