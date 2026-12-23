# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Entry of the all-reduce + Ergo sublayer boundary, routed by (hidden, world size). The communicator is built per
key; the op is its method ``comm.allreduce_residual_norm(...)``, which ``allreduce_residual_norm_blocker`` checks
(``_ROWS``: the row counts where it beats the stock all-reduces and the separate boundary kernel)."""

import torch
import torch.distributed as dist

from amd_kernels import routes
from amd_kernels.routes import Routes, Rows, first, prepare

_NAMES = ("hidden", "world")
_HOST = "amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.host"
_ROUTES = Routes("allreduce_residual_norm", {(8192, 4): _HOST, (8192, 8): _HOST}, _NAMES)
_COMM = Routes("ergo_boundary_comm", _ROUTES.hosts, _NAMES)
_OP = _ROUTES.op
# (world, with the shared expert's partial): measured on MI355X against vLLM's custom all-reduce of each partial (RCCL
# from 64 MiB a partial) and the Triton boundary, op against op (the package README, which also gives the narrower
# in-model spans); up to the kernel's 32768 rows (prefill chunks of a 32768-token step)
_ROWS = {
    (8, True): Rows((1, 32768)),
    (8, False): Rows((4, 144), (2048, 32768)),
    (4, True): Rows((7, 288)),
    (4, False): Rows((7, 72)),
}
# push_shared, against the boundary that sends both partials (8 ranks)
_PUSH_ROWS = Rows((18, 512))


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
    h, dev = key[0], comm.device
    if partial.ndim != 2 or partial.shape[1] != h:
        return f"{_OP}: partial must be [rows, {h}]"
    m = partial.shape[0]
    sent = None if isinstance(shared, host.PushedShared) else shared  # the shared partial this call still sends
    tensors = [partial, residual] + ([sent] if sent is not None else [])
    weights = [post_weight, branch_coef, residual_coef, next_weight]
    if shared is not None and shared_scale is not None:
        weights.append(shared_scale)
    return first(
        None if 1 <= m <= host.MAX_ROWS else f"{_OP}: {m} rows (the kernel takes 1..{host.MAX_ROWS})",
        None if all(t.is_contiguous() and t.device == dev and tuple(t.shape) == (m, h) for t in tensors) else
        f"{_OP}: partials and residual must be contiguous [rows, {h}] on the communicator device",
        None if partial.dtype == torch.bfloat16 and residual.dtype == torch.float32
        and (sent is None or sent.dtype == torch.bfloat16) else
        f"{_OP}: partials bf16, residual fp32",
        None if shared is None or shared_scale is not None else f"{_OP}: a shared partial needs shared_scale",
        None if all(w is not None and w.numel() == h and w.dtype == torch.float32
                    and w.is_contiguous() and w.device == dev for w in weights) else
        f"{_OP}: weights and coefficients must be contiguous fp32 [{h}] on the communicator device",
        None if residual_out is None or (residual_out.dtype == torch.float32 and residual_out.is_contiguous()
                                         and residual_out.device == dev and tuple(residual_out.shape) == (m, h)) else
        f"{_OP}: residual_out must be contiguous fp32 [rows, {h}] on the communicator device",
        None if next_input is None or (next_input.dtype == torch.bfloat16 and next_input.is_contiguous()
                                       and next_input.device == dev and tuple(next_input.shape) == (m, h)) else
        f"{_OP}: next_input must be contiguous bf16 [rows, {h}] on the communicator device",
        _ROWS[(comm.world, shared is not None)].blocker(_OP, m),
    )


def push_shared_blocker(comm, act, down) -> str | None:
    """None when ``comm.push_shared(act, down)`` serves these arguments and beats the boundary that sends both partials,
    else why not. It reads what is equal on all ranks: they decide alike."""
    op = "push_shared"
    if not routes.available():
        return f"{op}: needs gfx950 with FlyDSL"
    key = _ROUTES.owner(type(comm))
    if key is None or not comm.bufs:
        return f"{op}: no open boundary communicator"
    h, w = key[0], comm.world
    return first(
        None if act.device == down.device == comm.device else f"{op}: act and down must be on the communicator device",
        None if w == 8 else f"{op}: {w} ranks (the kernel takes 8)",
        None if act.dtype == down.dtype == torch.bfloat16 and act.is_contiguous() and down.is_contiguous() else
        f"{op}: act and down must be contiguous bf16",
        None if act.ndim == 2 and act.shape[1] == h // w and tuple(down.shape) == (h, h // w) else
        f"{op}: act [rows, {h // w}] and down [{h}, {h // w}]",
        _PUSH_ROWS.blocker(op, act.shape[0]),
    )
