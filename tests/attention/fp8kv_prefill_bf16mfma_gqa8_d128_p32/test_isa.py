# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""LLVM inserts no wait states around inline assembly, and the BF16 packs of the softmax are inline assembly. No inline
asm vector op may directly follow the transcendental (``v_exp`` ...) whose result it reads (1 wait state), and no MFMA
may directly follow the inline asm vector op whose result it reads (2 wait states). Only the schedule keeps that
distance, so a change that moves it shows here rather than as wrong outputs. Compiled in a subprocess, compile-only,
cache off, ISA dumped."""

import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

# (split-K, new K/V appended in the launch)
FORMS = ((1, False), (1, True), (8, True))


def _regs(operand):
    out = set()
    for lo, hi, one in re.findall(r"\bv(?:\[(\d+):(\d+)\]|(\d+)\b)", operand):
        out.update(range(int(lo), int(hi) + 1) if lo else [int(one)])
    return out


def _instructions(listing):
    """(text, is inline asm) of each instruction, in layout order."""
    asm = False
    for line in listing.splitlines():
        if "ASMSTART" in line or "ASMEND" in line:
            asm = "ASMSTART" in line
            continue
        text = line.split(";")[0].split("//")[0].strip()
        if text and not text.startswith(".") and not text.endswith(":"):
            yield text, asm


def _split(text):
    op, _, rest = text.partition(" ")
    operands = re.split(r",(?![^\[]*\])", rest)
    return op, _regs(operands[0]), _regs(" ".join(operands[1:]))


def hazards(listing):
    """(number of inline asm vector ops, the adjacent pairs that are a wait state short)."""
    instructions = list(_instructions(listing))
    found = []
    for (first, first_asm), (second, second_asm) in zip(instructions, instructions[1:]):
        op1, written, _ = _split(first)
        op2, _, read = _split(second)
        if not written & read:
            continue
        after_transcendental = second_asm and op2.startswith("v_") and re.match(r"v_(exp|log|rcp|rsq|sqrt)_", op1)
        before_mfma = first_asm and op1.startswith("v_") and op2.startswith("v_mfma")
        if after_transcendental or before_mfma:
            found.append((first, second))
    return sum(asm and text.startswith("v_") for text, asm in instructions), found


def test_inline_asm_keeps_its_wait_states(tmp_path):
    root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, COMPILE_ONLY="1", FLYDSL_COMPILE_ONLY="1", FLYDSL_COMPILE_ARCH="gfx950",
               FLYDSL_GPU_ARCH="gfx950", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(tmp_path),
               FLYDSL_RUNTIME_ENABLE_CACHE="0")
    for split_k, new_kv in FORMS:
        dump = tmp_path / f"s{split_k}_n{int(new_kv)}"
        env["FLYDSL_DUMP_DIR"] = str(dump)
        subprocess.run([sys.executable, "-m", "tests.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32.test_isa",
                        str(split_k), str(int(new_kv))], cwd=root, env=env, check=True)
        listings = glob.glob(f"{dump}/**/*.s", recursive=True)
        assert listings, (split_k, new_kv)
        asm_ops, found = 0, []
        for path in listings:
            n, bad = hazards(Path(path).read_text())
            asm_ops, found = asm_ops + n, found + bad
        assert asm_ops, "no inline asm vector op seen: the check reads nothing"
        assert not found, (split_k, new_kv, found[:4])


def _compile(split_k, new_kv):
    from amd_kernels.attention.fp8kv_prefill_bf16mfma_gqa8_d128_p32 import host as H

    q = torch.zeros(512, 8, 128, dtype=torch.bfloat16)
    kv = torch.zeros(16, 1, 32, 256, dtype=torch.uint8)
    pages = torch.zeros(1, 16, dtype=torch.int32)
    one = torch.ones(1)
    cu = torch.tensor([0, 512], dtype=torch.int32)
    lens = torch.tensor([512], dtype=torch.int32)
    new = torch.zeros(512, 128, dtype=torch.bfloat16)
    extra = dict(k_new=new, v_new=new, v_img=torch.zeros(1 << 20, dtype=torch.uint8)) if new_kv else {}
    H._module(split_k, new_kv).compile(
        q.reshape(-1), kv[:1].reshape(-1), pages, torch.zeros_like(q).reshape(-1), 1, 512, cu_seqlens_q=cu,
        seq_lens_kv=lens, page_stride=8192, softmax_scale=128**-0.5, q_descale=one, k_descale=one, v_descale=one,
        workspace=torch.zeros(1 << 20), stream=None, **extra)


if __name__ == "__main__":
    _compile(int(sys.argv[1]), bool(int(sys.argv[2])))
