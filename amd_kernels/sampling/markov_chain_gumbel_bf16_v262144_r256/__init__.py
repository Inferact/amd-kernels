# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Fused sequential Markov draft sampling of a DSpark speculator: 6 or 8 steps, vocabulary 262144, rank 256."""


def available() -> bool:
    """gfx950 with FlyDSL importable."""
    import torch

    if not torch.cuda.is_available() or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        return False
    try:
        import flydsl  # noqa: F401
    except ImportError:
        return False
    return True


from .host import MAX_ROWS, markov_chain, nrf_for, warmup_markov_chain
from .kernel import NWG as RESIDENT
from .reference import STEPS, R, V, markov_chain_reference

__all__ = ["MAX_ROWS", "R", "RESIDENT", "STEPS", "V", "available", "markov_chain", "markov_chain_reference", "nrf_for",
           "warmup_markov_chain"]
