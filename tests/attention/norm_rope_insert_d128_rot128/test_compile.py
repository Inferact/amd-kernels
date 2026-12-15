# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Nothing compiles after warm-up (root README, rule 4).

``kv_norm_rope_insert_multilayer`` compiles one variant per (layers, KV heads, page size); a deployment fixes them,
and the row count, the slots given and the per-layer slot mappings are runtime arguments. Warm the variant once with
the dummy run, then probe the served row counts (decode context rows and prefill chunks).
"""

import flydsl.compiler as flyc
import torch

from amd_kernels.attention.norm_rope_insert_d128_rot128.kv_norm_rope_insert_multilayer import (
    kv_norm_rope_insert_multilayer,
)

from .test_norm_rope_insert import EPS, make_multilayer, require_gfx950

ML_SERVED = [1, 7, 14, 56, 72, 144, 288, 2048, 4096, 16384, 32768]


def count_compiles(monkeypatch):
    compiled = []
    real = flyc.compile

    def counting(fn, *args, **kwargs):
        compiled.append(getattr(fn, "kernel_name", type(fn).__name__))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(flyc, "compile", counting)
    return compiled


@torch.inference_mode()
def test_multilayer_no_compile_after_warmup(monkeypatch):
    require_gfx950()
    gen = torch.Generator().manual_seed(2)
    kv, pos, weights, cs, caches, slots, = make_multilayer(ML_SERVED[-1], 16, 1, True, gen)
    shared = [slots[0]] * len(slots)

    def run(n, layer_slots, n_insert=None):
        maps = [s[:n] for s in (slots if layer_slots else shared)]
        kv_norm_rope_insert_multilayer(kv[:n], pos[:n], weights, cs, caches, maps, eps=EPS, n_insert=n_insert)

    run(ML_SERVED[0], False, 0)  # the dummy run (no valid slots)
    torch.cuda.synchronize()
    compiled = count_compiles(monkeypatch)
    for n in ML_SERVED[1:]:
        run(n, False)
        run(n, True)
        run(n, False, n // 2)
        assert not compiled, f"{n} rows compiled {compiled}"
