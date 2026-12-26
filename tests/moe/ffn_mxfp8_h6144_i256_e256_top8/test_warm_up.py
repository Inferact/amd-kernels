# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""``ffn_launch`` is an entry (``amd_kernels.warm_up``): the first call of a mode compiles every row count, and later
calls compile nothing. Compile-only: one process, a stand-in for the eight-rank state, no launches."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def scenario():
    from flydsl.compiler.jit_function import MlirCompiler

    from amd_kernels import warm_up
    from amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8 import MAX_S, FfnWeights, ffn_launch

    warm_up.set_auto(True)
    late, original = [], MlirCompiler.compile

    def spy(*a, **k):
        if warm_up._current.get() is not None and not warm_up._in_warm_up.get():
            late.append(1)
        return original(*a, **k)

    MlirCompiler.compile = spy
    word = torch.zeros(4, dtype=torch.int32, device="cuda")
    state = SimpleNamespace(tp=8, rank=0, group=None, compiled=set(), scratch=word, peer_table=word, epoch=word,
                            health=word, alarm=0)
    norm = torch.ones(6144, dtype=torch.bfloat16, device="cuda")
    weights = FfnWeights(*[word] * 6, shared=(word,) * 4, post_norm=norm)
    bad = []
    for n in (4, *range(1, MAX_S + 1)):
        x = torch.zeros(n, 6144, dtype=torch.bfloat16, device="cuda")
        before = len(late)
        ffn_launch(state, weights, x, x.clone(), slot=0)
        if len(late) > before:
            bad.append(n)
    torch.cuda.synchronize()
    return {"late": bad, "warmed": len(warm_up.warmed()), "touched": bool(word.any().item())}


def test_first_call_compiles_every_row_count():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    proc = subprocess.run([sys.executable, "-m", __name__], capture_output=True, text=True, timeout=1500,
                          env={**os.environ, "COMPILE_ONLY": "1"})
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result == {"late": [], "warmed": 1, "touched": False}, result


if __name__ == "__main__":
    print(json.dumps(scenario()))
