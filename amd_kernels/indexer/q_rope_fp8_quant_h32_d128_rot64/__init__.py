# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Indexer query RoPE (64 dims at ``rot_start``) + e4m3 quant with the scaled head weights, FlyDSL (gfx950).
The contract is ``reference.py``."""

from .host import q_rope_fp8_quant, supports_q_rope_fp8_quant

__all__ = ["q_rope_fp8_quant", "supports_q_rope_fp8_quant"]
