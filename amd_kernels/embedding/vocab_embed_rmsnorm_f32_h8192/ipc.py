# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""IPC handles of the shards and the L2 write-back that publishes them, adapted from
embedding/vocab_gather_h6144 (ipc.py, publish.py) of this repository."""
import ctypes
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch.distributed as dist
from amd_kernels.common import buffer_ops
from amd_kernels.common.hip_runtime import load_hip_runtime
from flydsl._mlir.dialects import llvm as _llvm

GROUPS = 64  # eight workgroups per XCD


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    lib = load_hip_runtime()
    lib.hipMemGetAddressRange.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.c_void_p]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    return lib


def alloc_handle(ptr: int) -> tuple[int, bytes]:
    """(base of the allocation holding ``ptr``, its IPC handle's 64 raw bytes)."""
    hip = _hip()
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    assert hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ptr) == 0
    h = _IpcHandle()
    assert hip.hipIpcGetMemHandle(ctypes.byref(h), base) == 0
    return base.value, ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))


def open_handle(raw: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), raw, len(raw))
    ptr = ctypes.c_void_p()
    assert _hip().hipIpcOpenMemHandle(ctypes.byref(ptr), h, 1) == 0
    return ptr.value


def close_handle(ptr: int) -> None:
    assert _hip().hipIpcCloseMemHandle(ctypes.c_void_p(ptr)) == 0


def exchange(obj, rank: int, group) -> list:
    """Every rank's ``obj`` (broadcasts on the CPU group)."""
    ranks = sorted(dist.get_process_group_ranks(group=group))
    out = [[None] for _ in ranks]
    out[rank][0] = obj
    for i, r in enumerate(ranks):
        dist.broadcast_object_list(out[i], src=r, group=group, device="cpu")
    return [o[0] for o in out]


@functools.cache
def compile_publish():
    @flyc.kernel(name="vocab_weight_publish_f32_h8192", known_block_size=[64, 1, 1])
    def kernel(done: fx.Tensor):
        _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="")
        if fx.thread_idx.x == 0:
            dst = buffer_ops.create_buffer_resource(done, num_records_bytes=GROUPS * 4)
            buffer_ops.buffer_store(fx.Int32(1), dst, fx.block_idx.x, cache_modifier=0x11)

    @flyc.jit
    def launch(done: fx.Tensor, stream: fx.Stream):
        kernel(done).launch(grid=(GROUPS, 1, 1), block=(64, 1, 1), stream=stream)

    launch.kernel_name = "vocab_weight_publish_f32_h8192"
    return launch
