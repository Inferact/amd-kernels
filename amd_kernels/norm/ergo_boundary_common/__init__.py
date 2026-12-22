# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Shape-agnostic entry of the all-reduce + Ergo sublayer boundary: the communicator of a (hidden, world) key from the
shape package that serves it (``_ROUTES`` of ``host.py``), imported on first use, and the reason a call has no kernel
or loses to the stock path (``*_blocker``)."""
from .host import (allreduce_residual_norm_blocker, allreduce_residual_norm_shapes, ergo_boundary_comm,
                   ergo_boundary_comm_blocker, prepare_ergo_boundary_comm, push_shared_blocker)

__all__ = ["allreduce_residual_norm_blocker", "allreduce_residual_norm_shapes", "ergo_boundary_comm",
           "ergo_boundary_comm_blocker", "prepare_ergo_boundary_comm", "push_shared_blocker"]
