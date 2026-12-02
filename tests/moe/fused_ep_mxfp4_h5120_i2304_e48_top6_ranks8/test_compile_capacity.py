# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The fused expert-parallel MoE compiles at every capacity (``tm``) and variant, with no GPU: FlyDSL builds the kernel
for gfx950 in compile-only mode from host tensors (``FLYDSL_GPU_ARCH``; a GPU host compiles for its own arch, gfx950).
The default capacity's launch is the one it had when ``TM`` was a constant (its kernel name has no ``_tm`` suffix); 2048
and 16384 (the dispatch's runtime chunk loop) and the shared-addend variant add their own names. A subprocess per variant:
compile-only mode is process-wide."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("flydsl")

VARIANTS = [
    dict(tm=1024, epr=48), dict(tm=2048, epr=49), dict(tm=16384, epr=49), dict(tm=16384, epr=63, quant_in=False),
    dict(tm=1024, epr=49, add_shared=True), dict(tm=16384, epr=49, add_shared=True),
]


def child(spec):
    import torch
    import flydsl.compiler as flyc
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import kernel as K
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e48_top6_ranks8 import layout as L

    tm, epr = spec["tm"], spec["epr"]
    quant_in, add_shared = spec.get("quant_in", True), spec.get("add_shared", False)
    kw = dict(world=8, epr=epr, nd=L.dispatch_nd(tm), nw=256, bm=128, kw=1, pf1=2, ni=2, nb1=3, tn2=256, pf2=3, nb2=3,
              hot=True, nwv=8, quant_in=quant_in, tm=tm)
    if add_shared:
        kw["add_shared"] = True
    fn = K.compile_fused(**kw)
    m = 8
    u8 = lambda n: torch.zeros(n, dtype=torch.uint8)  # noqa: E731
    i32 = lambda n: torch.zeros(n, dtype=torch.int32)  # noqa: E731
    bf = lambda n: torch.zeros(n, dtype=torch.bfloat16)  # noqa: E731
    args = [bf(m * 5120) if quant_in else u8(m * 5120), u8(m * 160), i32(m * 6), torch.zeros(m * 6),
            u8(epr * 4608 * 2560), u8(epr * 4608 * 160), u8(16), u8(16), u8(epr * 5120 * 1152), u8(epr * 5120 * 72),
            bf(m * 5120), i32(24576), i32(1024)]
    if add_shared:
        args.append(bf(m * 5120))
    args += [0, m, L.scratch_rows(8, epr, tm), *([0] * 16)]
    flyc.compile(fn, *args, 0)
    print(json.dumps({"name": fn.kernel_name}))


@pytest.mark.parametrize("spec", VARIANTS, ids=lambda s: "-".join(f"{k}{v}" for k, v in s.items()))
def test_variant_compiles(spec, tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ, COMPILE_ONLY="1", FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path), PYTHONPATH=root)
    env.setdefault("FLYDSL_GPU_ARCH", "gfx950")
    proc = subprocess.run([sys.executable, __file__, json.dumps(spec)], capture_output=True, text=True, env=env,
                          cwd=root, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    name = json.loads(proc.stdout.strip().splitlines()[-1])["name"]
    assert (f"_tm{spec['tm']}" in name) == (spec["tm"] != 1024)
    assert name.endswith("_sh") == spec.get("add_shared", False)
    assert ("_lag" in name) == (spec["tm"] != 1024)  # the GEMM1/GEMM2 interleaved work order above the default
    assert ("_rg3" in name) == (spec["tm"] != 1024)  # three reduce items per workgroup pass above the default
    assert f"_nd{128 if spec['tm'] == 1024 else 256}_" in name


if __name__ == "__main__":
    child(json.loads(sys.argv[1]))
