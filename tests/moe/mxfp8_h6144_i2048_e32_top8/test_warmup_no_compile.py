# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""After the first-call warm-up, calling every WARM_UP_TOKENS size compiles nothing."""

import json
import os
import subprocess
import sys

import pytest


def scenario():
    import torch
    from flydsl.compiler.jit_function import MlirCompiler
    from amd_kernels import warm_up
    from amd_kernels.moe.mxfp8_h6144_i2048_e32_top8 import (
        mxfp8_moe, mxfp8_moe_local, warm_up_mxfp8_moe, WARM_UP_TOKENS)
    from .workload import make_activation, make_weights

    warm_up.set_auto(True)
    warm_up.set_workers(1)
    torch.set_num_threads(8)
    _, w = make_weights()
    count = []
    original = MlirCompiler.compile

    def spy(self, *args, **kw):
        if warm_up._in_warm_up.get() or warm_up._current.get() is not None:
            count.append(1)
        return original(self, *args, **kw)

    MlirCompiler.compile = spy
    x = make_activation(1, seed=1)
    mxfp8_moe(x, w)  # triggers the entry's first-call warm-up of every WARM_UP_TOKENS size
    torch.cuda.synchronize()
    warm = len(count)
    late = []
    for m in WARM_UP_TOKENS:
        before = len(count)
        x = make_activation(m, seed=m)
        mxfp8_moe(x, w)
        if len(count) > before:
            late.append(m)
    torch.cuda.synchronize()
    warm_up_mxfp8_moe(w, partials=True)
    warm_up_mxfp8_moe(w, local=True)
    late_local = []
    for m in WARM_UP_TOKENS:
        before = len(count)
        x = make_activation(m, seed=100 + m)
        lid = torch.full((m, 8), -1, device="cuda", dtype=torch.int32)
        wt = torch.zeros((m, 8), device="cuda", dtype=torch.float32)
        mxfp8_moe_local(x, w, topk_weights=wt, topk_ids=lid)
        if len(count) > before:
            late_local.append(m)
    emap = torch.zeros((256,), device="cuda", dtype=torch.int32)
    late_local_map = []
    for m in WARM_UP_TOKENS:
        before = len(count)
        x = make_activation(m, seed=200 + m)
        gids = torch.zeros((m, 8), device="cuda", dtype=torch.int32)
        wt = torch.zeros((m, 8), device="cuda", dtype=torch.float32)
        mxfp8_moe_local(x, w, topk_weights=wt, topk_ids=gids, expert_map=emap)
        if len(count) > before:
            late_local_map.append(m)
    torch.cuda.synchronize()
    return {"warm_compiles": warm, "late": late, "late_local": late_local,
            "late_local_map": late_local_map,
            "warmed": len(warm_up.warmed()), "late_reported": warm_up.late_compiles()}


def test_warm_up_compiles_every_variant(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    env = {**os.environ, "FLYDSL_RUNTIME_ENABLE_CACHE": "1", "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "flydsl")}
    proc = subprocess.run([sys.executable, "-c", "from tests.moe.mxfp8_h6144_i2048_e32_top8.test_warmup_no_compile "
                          "import scenario; import json; print(json.dumps(scenario()))"],
                          capture_output=True, text=True, timeout=1800, env=env)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    print(result)
    assert result["warm_compiles"] > 0
    assert not result["late"]
    assert not result["late_local"]
    assert not result["late_local_map"]
    assert result["late_reported"] == 0
