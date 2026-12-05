---
name: add-kernel
description: "Workflow for adding a kernel to amd-kernels: a new shape package for an existing op entry, or a new op (a new `*_common` family). Use when asked to add, port or write a kernel, support a new shape, model or dtype for an op, or add an op entry (`<op>`, `<op>_blocker`, `prepare_<op>`) to amd-kernels."
---

# Adding a kernel to amd-kernels

The rules live elsewhere; this skill is the order of work and the gate after each step. Read them before you start:

- [Kernel rules](../../../README.md) (root README): FlyDSL only, the torch reference is the contract, every variant
  compiles before serving, one kernel per served shape, names, no atomic adds into outputs.
- [AGENTS.md](../../../AGENTS.md): comments, attribution of adapted code, README format, no history, no comparison
  with AITER.
- [docs/op_entries.md](../../../docs/op_entries.md): the op-entry contract (families, `Routes`, `Rows`, blockers,
  `prepare_*`, how callers use an entry).

Model your work on an existing package of the same category. The smallest complete example is
`amd_kernels/activation/clamp_silu_mul_mxfp8_i2304/` (kernel, host with `@entry`, reference, README), its family
`amd_kernels/activation/clamp_silu_mul_mxfp8_common/`, its tests `tests/activation/clamp_silu_mul_mxfp8_i2304/` and its
benchmark `benchmarks/activation/clamp_silu_mul_mxfp8_i2304/`.

## 1. Decide the case

| Question | Answer decides |
|---|---|
| Does `amd_kernels.<category>` already export the op (`<op>`, `<op>_blocker`)? | Yes: **case A**, a new shape package plus one `Routes` line. No: **case B**, a new family too. |
| Does the op bind a weight in its own layout, or need a workspace, communicator or precompiled variants? | Yes: the family needs `prepare_<op>` and a `Prepared` subclass. |
| Does the kernel beat the caller's current path only at some row counts? | Yes: the family needs `Rows` (step 5). |
| Is code adapted from another project (AITER, Triton, CK, ...)? | Yes: attribution header and docstring sentence per AGENTS.md. |

State the case and the shape key (the dimensions the kernel fixes) to the user before writing code.

## 2. The reference first

Create `amd_kernels/<category>/<op>_<shape>/reference.py`: one torch function per op, whose docstring states where
each rounding and quantization happens, the scale layouts, the accumulate dtype and the tolerance the tests use.
Write the contract test against it in `tests/<category>/<op>_<shape>/` before the kernel exists.

Gate: the reference runs on the served shapes, including the CUDA graph padding rows.

## 3. The kernel and its host

- `kernel.py`: FlyDSL only. No atomic adds into outputs; partials are summed in a fixed order.
- `host.py`: compile cache, launch, and the public function wrapped with `amd_kernels.warm_up.entry(name, mode=,
  sizes=, inputs=)` so that every variant compiles on the first call of each mode.
- `__init__.py`: export the function the family calls (same name as the op) and the references.
- Package name per rule 6: computation plus shape tokens (`h`, `i`, `e`, `n` / `k`, `top<k>`, `ranks<n>`); never a
  model release or a version.

Gate, on one gfx950 GPU:

```bash
pip install --no-deps -e . && source env.sh
python3 -m pytest tests/<category>/<op>_<shape> -q
```

The tests cover at least: the contract against `reference.py` (bit for bit where the kernel matches exactly, else the
tolerance the reference states), the served shapes and padding rows, CUDA graph capture and replay, and a warm-up
test that walks the sizes and asserts nothing compiles afterwards (see `test_warmup_no_compile_after` in the example).

## 4. The entry

Case A: add the key to the family's `Routes` table in `amd_kernels/<category>/<op>_common/host.py`. The family may
need nothing else; check that its blocker's shape checks accept the new key.

Case B: create `amd_kernels/<category>/<op>_common/` with:

- `host.py`: `_ROUTES = Routes(op, {key: "amd_kernels.<category>.<package>"}, names)`, `<op>`, `<op>_blocker`
  (**the op's arguments**, host metadata only, cheapest checks first via `first(...)`), `<op>_shapes`, and
  `prepare_<op>` returning a `Prepared` subclass or a reason string when the op binds state;
- `__init__.py` with `__all__`; a `README.md` (what it does, entry points, performance, tests; at most 60 lines);
- the re-export in `amd_kernels/<category>/__init__.py` (`from . import <op>_common`, `from .<op>_common import *`,
  its `__all__` in the category's).

Gate, host only:

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_entry_convention.py \
    tests/test_op_entries.py tests/test_op_entries_prepare.py
```

Case B also adds its cases to `tests/test_op_entries.py` (routing to the package, an uncovered key declining with a
reason) and, with `prepare_<op>`, to `tests/test_op_entries_prepare.py`.

## 5. Measure, then set the rows

Add `benchmarks/<category>/<op>_<shape>/benchmark_<name>.py`: CUDA graph replay over inputs larger than the LLC,
against the path the caller serves today, over the served row counts. If the kernel loses at some row counts, put the
winning spans in the family's `Rows` so its blocker declines the rest.

**Stop and ask the user** before writing `Rows` or a performance table: they come from a measurement on the target
GPU, never from an estimate. Ask which path is the baseline if the caller's current path is not obvious.

## 6. Docs and index

- The package's `README.md`: four sections (what it does, entry points, performance table from step 5, tests), at
  most 60 lines.
- One line for each new package or family in [`amd_kernels/README.md`](../../../amd_kernels/README.md).

## 7. Before the PR

- [ ] The caller-facing names are exported from `amd_kernels.<category>` only; no caller needs a shape package path.
- [ ] Every blocker takes its op's arguments and reads host metadata only.
- [ ] Measured row ranges live in `Rows` (or the shape package's tuned rows), not in a caller.
- [ ] A weight-binding op has `prepare_<op>`, which compiles every variant the caller can hit.
- [ ] The kernel matches its `reference.py`; tests cover the served shapes, padding rows, graph replay and warm-up.
- [ ] Adapted code carries its attribution; comments and READMEs hold no history and no comparison with AITER.
- [ ] Host-only convention tests and the package tests pass; the commands and their results go in the PR body.

## Do not

- Add a shape table, a row table or a `_SHAPE_HOSTS`-style lookup outside `Routes` / `Rows`.
- Make an entry's import pull in a shape package or FlyDSL (the convention test checks this).
- Branch another shape's kernel to serve a new shape; give the new shape its own package (rule 5).
- Invent a measured number; ask for the run instead.
