# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The 8-wave tier (every rank with more than 48 tokens), in the shuffled and row weight layouts, with the MXFP8 return,
and with 41 experts a rank in the row layout: no ``s_waitcnt vmcnt`` sits between the GEMM2 epilogue's remote row stores
(such a wait holds the workgroup until the earlier stores' remote acknowledgements arrive; the compiler places one there
when a returning load is still pending where the tile's two weight-cache copies split, so nothing returning is issued
before that split); the scalar READY poll reloads the counter inside its spin loop (a reload hoisted out of the loop
spins on a stale value); no vector wait sits between a spin's exit and the activation ring's first stage (it would
retire the tile's weight loads before any activation stage is issued); no VALU writes a store's data registers within 2
wait states of a store of more than 64 bits (the data is read after issue, and the compiler does not guard inline-asm
stores); and no ``v_readlane`` / ``v_writelane`` sits between two MFMAs of the GEMM2 tile (scalar registers spilled to
vector lanes and reloaded among its MFMAs). Compiled in a subprocess, compile-only, cache off, ISA dumped."""

import bisect
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

# (w2 rows, MXFP8 return, experts a rank)
BUILDS = ((False, False, 32), (True, False, 32), (False, True, 32), (True, False, 41))


def require_gfx950():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
        pytest.skip("needs gfx950")


def _launchers():
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import host
    from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.kernel import compile_fused

    out = []
    for w2r, fp8, epr in BUILDS:
        bm, kw, pf1, ni, nb1, tn2, pf2, nb2, hot, nwv, nw = host.config_for(host.MAX_TOKENS, w2r)
        assert nwv == 8
        out.append(compile_fused(world=8, epr=epr, nd=host.ND, nw=nw, bm=bm, kw=kw, pf1=pf1, ni=ni, nb1=nb1, tn2=tn2,
                                 pf2=pf2, nb2=nb2, hot=hot, nwv=nwv, quant_in=True, fp8_ret=fp8, w2r=int(w2r),
                                 sq_from=host.SQ_FROM))
    return out


def store_runs(lines):
    """Runs of system-scope stores after the first MFMA (the GEMM2 epilogue's remote rows; split at a barrier or an
    MFMA), each with the vmcnt waits between its first and last store."""
    mfma = next(i for i, line in enumerate(lines) if "v_mfma" in line)
    stores = [i for i, line in enumerate(lines)
              if i > mfma and re.match(r"\s*global_store_\w+ v\[\d+:\d+\], v[\[\d].*off sc0 sc1", line)]
    runs, cur = [], []
    for i in stores:
        if cur and any("s_barrier" in lines[k] or "v_mfma" in lines[k] for k in range(cur[-1], i)):
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    return [(r, [lines[k].strip() for k in range(r[0], r[-1]) if "s_waitcnt" in lines[k] and "vmcnt" in lines[k]])
            for r in runs if len(r) >= 2]


def polls_in_loops(lines, span=40):
    """The scalar ``s_load_dword ... glc`` counter reads that sit in a short loop body: the nearest label above the
    load is the target of a branch at most ``span`` lines below it (the spin's back edge)."""
    out = []
    for i, line in enumerate(lines):
        if not re.match(r"\s*s_load_dword s\d+, s\[\d+:\d+\], 0x0 glc", line):
            continue
        label = next((lines[k].split(":")[0] for k in range(i - 1, max(i - span, 0), -1)
                      if re.match(r"\.LBB\w+:", lines[k])), None)
        if label and any(re.match(rf"\s*s_c?branch\w* {re.escape(label)}$", lines[k].split(";")[0].rstrip())
                         for k in range(i + 1, min(i + span, len(lines)))):
            out.append(i)
    return out


def entry_waits(lines):
    """For each in-loop READY poll: the index of the next activation stage issue (``... offen lds``, None if there is
    none) and the vmcnt waits between the poll and it."""
    out = []
    for p in polls_in_loops(lines):
        dma = next((k for k in range(p, len(lines)) if "offen lds" in lines[k]), None)
        end = len(lines) if dma is None else dma
        waits = [lines[k].strip() for k in range(p, end) if "s_waitcnt" in lines[k] and "vmcnt" in lines[k]]
        out.append((p, dma, waits))
    return out


def _vregs(tok):
    m = re.fullmatch(r"v(\d+)", tok) or re.fullmatch(r"v\[(\d+):(\d+)\]", tok)
    return set(range(int(m.group(1)), int(m.group(m.lastindex)) + 1)) if m else set()


def store_data_hazards(lines, wait_states=2):
    """Stores of more than 64 bits whose data registers a VALU writes within ``wait_states`` of the store (``s_nop n``
    counts n + 1, any other instruction 1; layout order)."""
    ins = [line.split(";")[0].strip() for line in lines]
    ins = [re.sub(r"\s+", " ", x) for x in ins if x and not x.startswith(".") and not x.endswith(":")]
    out = []
    for i, x in enumerate(ins):
        op, _, rest = x.partition(" ")
        if not re.fullmatch(r"(global|flat|scratch|buffer)_store_dwordx[34]", op):
            continue
        ops = [o.strip() for o in rest.split(",")]
        data = _vregs(ops[0] if op.startswith("buffer_") else ops[1])
        ws, j = 0, i + 1
        while j < len(ins) and ws < wait_states:
            nop, _, nrest = ins[j].partition(" ")
            if nop == "s_nop":
                ws += int(nrest.split(",")[0], 0) + 1
            else:
                dst = nrest.split(",")[0].strip()
                if nop.startswith("v_") and not nop.startswith(("v_cmp", "v_readlane", "v_readfirstlane")) and \
                        _vregs(dst) & data:
                    out.append((x, ins[j]))
                ws += 1
            j += 1
    return out


def gemm2_lane_ops(lines, gap=40):
    """The ``v_readlane`` / ``v_writelane`` lines between two MFMAs at most ``gap`` instructions apart in the GEMM2 tile
    bodies (from each in-loop READY poll to the first remote row store after it), and the number of MFMAs there."""
    store = re.compile(r"\s*global_store_\w+ v\[\d+:\d+\], v[\[\d].*off sc0 sc1")
    ops, nmf = set(), 0
    for p in polls_in_loops(lines):
        end = next((k for k in range(p, len(lines)) if store.match(lines[k])), len(lines))
        ins = [(k, lines[k].split(";")[0].strip()) for k in range(p, end)]
        ins = [(k, x) for k, x in ins if x and not x.startswith(".") and not x.endswith(":")]
        mf = [i for i, (_, x) in enumerate(ins) if x.startswith("v_mfma")]
        nmf += len(mf)
        for i, (k, x) in enumerate(ins):
            j = bisect.bisect_left(mf, i)
            if x.startswith(("v_readlane_b32", "v_writelane_b32")) and 0 < j < len(mf) and mf[j] - mf[j - 1] <= gap:
                ops.add(k)
    return ops, nmf


def test_8wave_gemm2_codegen_properties(tmp_path):
    require_gfx950()
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, AKR_COMPILE_ONLY="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(tmp_path),
               FLYDSL_RUNTIME_ENABLE_CACHE="0")
    module = "tests.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8.test_isa"
    subprocess.run([sys.executable, "-m", module], cwd=root, env=env, check=True)
    for exe in _launchers():
        isa = sorted(glob.glob(f"{tmp_path}/{exe.kernel_name}/*final_isa*.s") or
                     glob.glob(f"{tmp_path}/{exe.kernel_name}/*.s"))
        assert isa, exe.kernel_name
        lines = Path(isa[-1]).read_text().splitlines()
        runs = store_runs(lines)
        assert runs, exe.kernel_name  # not vacuous
        for run, waits in runs:
            assert not waits, (exe.kernel_name, run[0], waits)
        assert len(polls_in_loops(lines)) >= 2, exe.kernel_name  # one spin per copy of the tile body
        for poll, dma, waits in entry_waits(lines):
            assert dma is not None and not waits, (exe.kernel_name, poll, dma, waits)
        assert not store_data_hazards(lines), (exe.kernel_name, store_data_hazards(lines)[:4])
        ops, nmf = gemm2_lane_ops(lines)
        assert nmf, exe.kernel_name  # not vacuous
        assert not ops, (exe.kernel_name, sorted(ops)[:4])


if __name__ == "__main__":
    from amd_kernels.common.tensor_shim import _run_compiled

    d = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
    for exe in _launchers():
        _run_compiled(exe, d, d, d, d, d, d, d, d, d, d, d, d, d, d, 0, 1024, 1024, 0, *[0] * 16,
                      torch.cuda.current_stream())
