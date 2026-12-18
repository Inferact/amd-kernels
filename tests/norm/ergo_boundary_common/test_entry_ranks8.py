# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""On 8 and 4 ranks: the communicator from the entry is the package's; at row counts where the fused call wins (with
the shared expert's partial, and a prefill chunk without it) the reason is None and the call matches the reference;
row counts where the stock path is faster, unsupported arguments and a closed communicator get a reason."""
import importlib

import torch
import torch.distributed as dist

from tests.multi_gpu import run_on_gpus
from tests.multi_gpu8 import run_on_8_gpus
from tests.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.test_allreduce import check
from tests.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.workload import EPS, H, make

SERVED = {8: (1, 288, 16385, 32768), 4: (7, 288)}
# 8 ranks, branch only (post-attention): a prefill chunk above 16384 rows, workgroups with unequal row counts
SERVED_BRANCH = {8: (24577,), 4: ()}


def body(rank, errors):
    from amd_kernels.norm import ergo_boundary_common as N
    from amd_kernels.norm.ergo_boundary_common import host as entry

    world = dist.get_world_size()
    dev = torch.device("cuda", rank)
    group = dist.group.WORLD
    host = importlib.import_module(entry._COMM.hosts[(H, world)])
    if N.ergo_boundary_comm_blocker(rank, group, dev, hidden=H) is not None:
        errors.append(f"rank {rank}: factory reason")
    if "no kernel for hidden=7168" not in N.prepare_ergo_boundary_comm(rank, group, dev, hidden=7168):
        errors.append(f"rank {rank}: no reason for hidden 7168")
    comm = N.prepare_ergo_boundary_comm(rank, group, dev, hidden=H)
    if type(comm) is not host.ErgoBoundaryComm:
        errors.append(f"rank {rank}: factory built a {type(comm)}")
        return

    for m in SERVED[world]:
        parts, shared, residual, pw, bc, rc, nw, ss = make(m, m, dev, world)
        a = (parts[rank], residual, pw, bc, rc, nw, EPS, shared[rank], ss)
        if N.allreduce_residual_norm_blocker(comm, *a) is not None:
            errors.append(f"rank {rank}: reason on served rows {m}")
        rout, nxt = comm.allreduce_residual_norm(*a)
        torch.cuda.synchronize()
        try:
            check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, True, ("entry", m))
        except AssertionError as e:
            errors.append(f"rank {rank}: {e}")

    for m in SERVED_BRANCH[world]:
        parts, shared, residual, pw, bc, rc, nw, ss = make(m, m, dev, world)
        a = (parts[rank], residual, pw, bc, rc, nw, EPS)
        if N.allreduce_residual_norm_blocker(comm, *a) is not None:
            errors.append(f"rank {rank}: reason on served branch-only rows {m}")
        rout, nxt = comm.allreduce_residual_norm(*a)
        torch.cuda.synchronize()
        try:
            check(rout, nxt, parts, shared, residual, pw, bc, rc, nw, ss, False, ("entry branch", m))
        except AssertionError as e:
            errors.append(f"rank {rank}: {e}")
        del parts, shared, residual

    parts, shared, residual, pw, bc, rc, nw, ss = make(200, 3, dev, world)  # 200 rows: the stock path without shared
    a = (parts[rank], residual, pw, bc, rc, nw, EPS)
    m_ok = SERVED[world][0]
    a_ok = (parts[rank][:m_ok], residual[:m_ok], pw, bc, rc, nw, EPS)
    reasons = {
        "stock faster": N.allreduce_residual_norm_blocker(comm, *a),
        "stock faster without shared": N.allreduce_residual_norm_blocker(comm, parts[rank][:1], residual[:1],
                                                                         *a[2:]),
        "dtypes": N.allreduce_residual_norm_blocker(comm, parts[rank], residual.bfloat16(), *a[2:]),
        "shared scale": N.allreduce_residual_norm_blocker(comm, *a, shared[rank], None),
        "0d partial": N.allreduce_residual_norm_blocker(comm, torch.zeros((), device=dev, dtype=torch.bfloat16),
                                                        *a_ok[1:]),
        "bad weight": N.allreduce_residual_norm_blocker(comm, a_ok[0], a_ok[1], pw.half(), *a_ok[3:]),
        "bad shared_scale": N.allreduce_residual_norm_blocker(comm, *a_ok, shared[rank][:m_ok], ss.half()),
        "cpu residual_out": N.allreduce_residual_norm_blocker(comm, *a_ok, shared[rank][:m_ok], ss,
                                                              residual_out=residual[:m_ok].cpu()),
        "cpu next_input": N.allreduce_residual_norm_blocker(comm, *a_ok, shared[rank][:m_ok], ss,
                                                            next_input=parts[rank][:m_ok].cpu()),
    }
    expect = {
        "stock faster": "at 200 rows the served path is faster",
        "stock faster without shared": "at 1 rows the served path is faster",
        "dtypes": "partials bf16, residual fp32",
        "shared scale": "a shared partial needs shared_scale",
        "0d partial": "partial must be [rows, 8192]",
        "bad weight": "weights and coefficients must be contiguous fp32",
        "bad shared_scale": "weights and coefficients must be contiguous fp32",
        "cpu residual_out": "residual_out must be contiguous fp32",
        "cpu next_input": "next_input must be contiguous bf16",
    }
    for k, r in reasons.items():
        if r is None or expect[k] not in r:
            errors.append(f"rank {rank}: {k}: {r!r}")
    # _launch itself rejects 0-D partial and wrong-device pre-allocated outputs
    for tag, call in (
        ("0d launch", lambda: comm._launch(torch.zeros((), device=dev, dtype=torch.bfloat16), *a_ok[1:], None, None)),
        ("cpu residual_out launch", lambda: comm._launch(*a_ok, None, None, residual_out=residual[:m_ok].cpu())),
        ("cpu next_input launch", lambda: comm._launch(*a_ok, None, None, next_input=parts[rank][:m_ok].cpu())),
    ):
        try:
            call()
            errors.append(f"rank {rank}: {tag}: did not raise ValueError")
        except ValueError:
            pass
    if host._mode(comm, *a_ok) != (world, False, False) or host._mode(
            comm, *a_ok, shared[rank][:m_ok], ss) != (world, True, False):
        errors.append(f"rank {rank}: _mode did not include world={world}")
    comm.close()
    r = N.allreduce_residual_norm_blocker(comm, *a)
    if r is None or "closed" not in r:
        errors.append(f"rank {rank}: closed: {r!r}")


def test_ergo_boundary_entry_on_8_ranks():
    run_on_8_gpus(body, timeout=900)


def test_ergo_boundary_entry_on_4_ranks():
    run_on_gpus(body, world=4, timeout=900)
