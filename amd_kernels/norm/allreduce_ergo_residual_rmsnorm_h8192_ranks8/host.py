# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank mailbox buffers and the entry of the all-reduce + Ergo sublayer boundary kernel.

Adapted from norm/allreduce_attnres_rmsnorm_h7168_ranks8/host.py of this repository.
"""
import ctypes

import torch
import torch.distributed as dist

from amd_kernels import warm_up
from amd_kernels.common import hip_runtime as ops

from . import kernel as K
from .ipc import _f32_bits, _run_compiled, exchange
from .kernel import BUF_BYTES, H, MAX_SLOTS, PUSH_MAX_ROWS, WORLDS, grid_for

NAME = "norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8"
MAX_ROWS = 32768
COMBINED_MIN_ROWS = 28  # measured: two slices faster at 7 and 14 rows, combined at 28 (benchmark --variants)


def combined(m: int, shared: bool) -> bool:
    """Whether an ``m``-row call with the shared expert runs the ``combined`` kernel variant."""
    return shared and m >= COMBINED_MIN_ROWS


class PushedShared:
    """``rows`` rows of the shared expert's partial are in their owners' mailboxes (``push_shared``)."""

    def __init__(self, rows: int):
        self.rows = rows


class _DevicePointer:
    """A raw device allocation as a tensor (``__cuda_array_interface__``)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def _release(ptr, peer):
    hip = ops._hip()
    fn = hip.hipIpcCloseMemHandle if peer else hip.hipFree
    fn.argtypes = [ctypes.c_void_p]
    rc = fn(ctypes.c_void_p(ptr))
    assert rc == 0, f"HIP buffer release failed: {rc}"


def _mode(comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared=None,
          shared_scale=None, residual_out=None, next_input=None):
    """What a call fixes about its kernel besides the row count (``amd_kernels.warm_up``)."""
    if isinstance(shared, PushedShared):
        return (comm.world, True, "pushed")
    return (comm.world, shared is not None, combined(partial.shape[0], shared is not None))


def _sizes(mode):
    return (COMBINED_MIN_ROWS if mode[2] else 1,)


def _inputs(mode, n, comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared=None,
            shared_scale=None, residual_out=None, next_input=None):
    dev = partial.device
    z = torch.zeros(n, H, dtype=torch.bfloat16, device=dev)
    s = PushedShared(n) if mode[2] == "pushed" else z.clone() if shared is not None else None
    return (comm, z, torch.zeros(n, H, dtype=torch.float32, device=dev), post_weight, branch_coef, residual_coef,
            next_weight, eps, s, shared_scale), {}


@warm_up.entry(NAME, mode=_mode, sizes=_sizes, inputs=_inputs)
def allreduce_residual_norm(comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                            shared=None, shared_scale=None, residual_out=None, next_input=None):
    """Reduce ``partial`` (and ``shared``) over the ranks and run the Ergo sublayer boundary (reference.py).
    Returns (residual_out fp32, next_input bf16), into ``residual_out`` / ``next_input`` when given."""
    return comm._launch(partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared,
                        shared_scale, residual_out, next_input)


def _push_inputs(mode, n, comm, act, down):
    return (comm, torch.zeros(n, act.shape[1], dtype=act.dtype, device=act.device), down), {}


@warm_up.entry(NAME + "/push", mode=lambda comm, act, down: (), sizes=lambda mode: (64, 128, PUSH_MAX_ROWS),
               inputs=_push_inputs)
def push_shared(comm, act, down):
    """Store ``act @ down^T``, this rank's partial of the shared expert, into its owners' mailboxes."""
    from . import push_down as P

    m, b, exe = act.shape[0], down.t(), P.compile_push_down(tile=P.tile_for(act.shape[0]))
    _run_compiled(exe, P.G._dynamic_tensor_arg(act, 1), P.G._dynamic_tensor_arg(b, 0), comm.buf_table.data_ptr(),
                  comm.counts.data_ptr(), grid_for(m, pushed=True), comm.rank, exe.param, torch.cuda.current_stream())


class ErgoBoundaryComm:
    """One communicator per stream, created collectively on four or eight ranks (``dist`` group with a CPU backend).
    Every call runs on the current stream, in the same order on every rank, with the same row count (1 ..
    ``MAX_ROWS``). Nothing is registered for graph capture; 32 MiB of mailboxes per rank."""

    def __init__(self, rank, group, device):
        self.world = dist.get_world_size(group)
        if self.world not in WORLDS:
            raise ValueError(f"{WORLDS} ranks supported")
        device = torch.device(device)
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.current_device() != device.index or dist.get_rank(group) != rank:
            raise ValueError("select this rank device before creating the communicator")
        self.rank, self.group, self.device = rank, group, device
        ptr, handle = ops.allocate_shared_buffer_and_handle(BUF_BYTES)
        peers = exchange(handle, rank, group, self.world)
        self.bufs = [ptr if r == rank else ops.open_mem_handle(peers[r]) for r in range(self.world)]
        torch.as_tensor(_DevicePointer(ptr, BUF_BYTES), device=device).fill_(255)
        self.buf_table = torch.tensor(self.bufs, dtype=torch.int64, device=device)
        self.counts = torch.zeros(MAX_SLOTS, dtype=torch.int32, device=device)
        self._pushed = None  # a push whose boundary call has not come
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def _launch(self, x, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared, shared_scale,
                residual_out=None, next_input=None):
        if not self.bufs:
            raise RuntimeError("communicator is closed")
        if x.ndim != 2 or not (0 < x.shape[0] <= MAX_ROWS and x.shape[1] == H):
            raise ValueError(f"expected 1..{MAX_ROWS} rows of hidden {H}")
        m = x.shape[0]
        dev = self.device
        pushed = isinstance(shared, PushedShared)
        if pushed and shared.rows != m:
            raise ValueError(f"{shared.rows} rows were pushed, the call has {m}")
        tensors = [(x, torch.bfloat16), (residual, torch.float32)]
        if shared is not None and not pushed:
            tensors.append((shared, torch.bfloat16))
        for t, dt in tensors:
            if t.dtype != dt or not t.is_contiguous() or t.device != dev or tuple(t.shape) != (m, H):
                raise ValueError("partials bf16 and the residual fp32, contiguous [rows, 8192] on the device")
        weights = [post_weight, branch_coef, residual_coef, next_weight]
        if shared is not None:
            weights.append(shared_scale)
        for w in weights:
            if w is None or w.numel() != H or w.dtype != torch.float32 or not w.is_contiguous() or w.device != dev:
                raise ValueError("weights and coefficients must be contiguous fp32 [8192]")
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        if next_input is None:
            next_input = torch.empty_like(x)
        if not (residual_out.shape == residual.shape and residual_out.dtype == torch.float32
                and residual_out.is_contiguous() and residual_out.device == dev
                and next_input.shape == x.shape and next_input.dtype == torch.bfloat16
                and next_input.is_contiguous() and next_input.device == dev):
            raise ValueError("residual_out fp32 and next_input bf16, contiguous [rows, 8192] on the device")
        _run_compiled(
            K.compile_allreduce_ergo_residual_rmsnorm(shared is not None, self.world,
                                                      pushed or combined(m, shared is not None), pushed),
            m, grid_for(m, pushed), self.rank, x.data_ptr(),
            shared.data_ptr() if shared is not None and not pushed else 0, self.buf_table.data_ptr(),
            self.counts.data_ptr(),
            residual.data_ptr(), residual_out.data_ptr(), post_weight.data_ptr(), branch_coef.data_ptr(),
            residual_coef.data_ptr(), next_weight.data_ptr(), shared_scale.data_ptr() if shared is not None else 0,
            next_input.data_ptr(), _f32_bits(eps), torch.cuda.current_stream())
        return residual_out, next_input

    def allreduce_residual_norm(self, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                                shared=None, shared_scale=None, residual_out=None, next_input=None):
        """The entry of this package on this communicator."""
        if self._pushed is not (shared if isinstance(shared, PushedShared) else None):
            raise RuntimeError("the call after push_shared must take its result, and only that call may")
        out = allreduce_residual_norm(self, partial, residual, post_weight, branch_coef, residual_coef, next_weight,
                                      eps, shared, shared_scale, residual_out, next_input)
        self._pushed = None
        return out

    def push_shared(self, act, down) -> PushedShared:
        """Send this rank's partial of the shared expert, ``act [rows, 1024] @ down [8192, 1024]^T`` (bf16), ahead of
        the boundary: the result is the ``shared`` of this communicator's next call, on every rank. The launch waits for
        no other rank. On another stream it must be ordered after the communicator's previous call, whose slots it
        fills, and before the next one (a fork and a join).

        Peers read what was pushed, so a push cannot be taken back: once its call has failed or was left out, every
        later use of the communicator raises."""
        if not self.bufs:
            raise RuntimeError("communicator is closed")
        if self._pushed is not None:
            raise RuntimeError("the last push_shared has not been used by a boundary call")
        w = H // self.world
        if self.world != 8:
            raise ValueError("push_shared: 8 ranks supported")
        if act.ndim != 2 or not 0 < act.shape[0] <= PUSH_MAX_ROWS or act.shape[1] != w or tuple(down.shape) != (H, w):
            raise ValueError(f"push_shared: expected act [1..{PUSH_MAX_ROWS}, {w}] and down [{H}, {w}]")
        for t in (act, down):
            if t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device != self.device:
                raise ValueError("push_shared: act and down must be contiguous bf16 on the device")
        self._pushed = PushedShared(act.shape[0])
        push_shared(self, act, down)
        return self._pushed

    def close(self):
        if not self.bufs:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        for r, p in enumerate(self.bufs):
            _release(p, r != self.rank)
        self.bufs = []
