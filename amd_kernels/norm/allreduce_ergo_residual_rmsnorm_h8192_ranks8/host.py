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
from .kernel import BUF_BYTES, H, MAX_SLOTS, WORLDS, grid_for

NAME = "norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8"
MAX_ROWS = 32768
COMBINED_MIN_ROWS = 28  # measured: two slices faster at 7 and 14 rows, combined at 28 (benchmark --variants)


def combined(m: int, shared: bool) -> bool:
    """Whether an ``m``-row call with the shared expert runs the ``combined`` kernel variant."""
    return shared and m >= COMBINED_MIN_ROWS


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
    return (comm.world, shared is not None, combined(partial.shape[0], shared is not None))


def _sizes(mode):
    return (COMBINED_MIN_ROWS if mode[2] else 1,)


def _inputs(mode, n, comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared=None,
            shared_scale=None, residual_out=None, next_input=None):
    dev = partial.device
    z = torch.zeros(n, H, dtype=torch.bfloat16, device=dev)
    return (comm, z, torch.zeros(n, H, dtype=torch.float32, device=dev), post_weight, branch_coef, residual_coef,
            next_weight, eps, z.clone() if shared is not None else None, shared_scale), {}


@warm_up.entry(NAME, mode=_mode, sizes=_sizes, inputs=_inputs)
def allreduce_residual_norm(comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                            shared=None, shared_scale=None, residual_out=None, next_input=None):
    """Reduce ``partial`` (and ``shared``) over the ranks and run the Ergo sublayer boundary (reference.py).
    Returns (residual_out fp32, next_input bf16), into ``residual_out`` / ``next_input`` when given."""
    return comm._launch(partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared,
                        shared_scale, residual_out, next_input)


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
        tensors = [(x, torch.bfloat16), (residual, torch.float32)] + ([(shared, torch.bfloat16)] if shared is not None
                                                                     else [])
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
            K.compile_allreduce_ergo_residual_rmsnorm(shared is not None, self.world, combined(m, shared is not None)),
            m, grid_for(m), self.rank, x.data_ptr(),
            shared.data_ptr() if shared is not None else 0, self.buf_table.data_ptr(), self.counts.data_ptr(),
            residual.data_ptr(), residual_out.data_ptr(), post_weight.data_ptr(), branch_coef.data_ptr(),
            residual_coef.data_ptr(), next_weight.data_ptr(), shared_scale.data_ptr() if shared is not None else 0,
            next_input.data_ptr(), _f32_bits(eps), torch.cuda.current_stream())
        return residual_out, next_input

    def allreduce_residual_norm(self, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                                shared=None, shared_scale=None, residual_out=None, next_input=None):
        """The entry of this package on this communicator."""
        return allreduce_residual_norm(self, partial, residual, post_weight, branch_coef, residual_coef, next_weight,
                                       eps, shared, shared_scale, residual_out, next_input)

    def close(self):
        if not self.bufs:
            return
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        for r, p in enumerate(self.bufs):
            _release(p, r != self.rank)
        self.bufs = []
