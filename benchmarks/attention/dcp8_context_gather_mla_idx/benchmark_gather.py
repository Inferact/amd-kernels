# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Time synchronized eight-rank graph replay after byte-exact validation."""

from tests.attention.dcp8_context_gather_mla_idx.test_gather import worker
from tests.multi_gpu8 import run_on_8_gpus

if __name__ == "__main__":
    run_on_8_gpus(worker, True)
