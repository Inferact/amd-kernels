# Op entries: how callers reach a kernel

Callers (vLLM) never import a kernel package. They import an **op entry** from `amd_kernels.<category>`, ask it
whether it serves a call, and either run it or keep their own path. This page explains that contract and walks
through adding a kernel: a new shape for an existing op, or a new op.

The rules are short; the code is the reference:

- the convention: [`amd_kernels/README.md`](../amd_kernels/README.md) ("Op entries");
- the building blocks: [`amd_kernels/routes.py`](../amd_kernels/routes.py);
- the checks that keep every category on the convention:
  [`tests/test_entry_convention.py`](../tests/test_entry_convention.py).

## Three layers

```mermaid
flowchart TB
    CAT["category: amd_kernels.activation, .attention, .gemm, ...<br/>__init__.py only re-exports"]
    FAM["family: category/op_common<br/>the op entry, its Routes table, blocker, prepare"]
    P1["shape package<br/>category/op_shape<br/>kernel.py, host.py, reference.py"]
    P2["shape package<br/>another shape"]
    CAT --> FAM
    FAM -- "Routes: key -> package" --> P1
    FAM -- "Routes: key -> package" --> P2
```

| Layer | Example | Holds | Callers import it? |
|---|---|---|---|
| Category | `amd_kernels/activation/__init__.py` | Re-exports of its families' `__all__`; no logic | Yes, only this |
| Family | `amd_kernels/activation/clamp_silu_mul_mxfp8_common/` | The entry functions, the `Routes` table, the measured `Rows` | No |
| Shape package | `amd_kernels/activation/clamp_silu_mul_mxfp8_i2304/` | The FlyDSL kernel for one shape, its `reference.py`, its README | No |

Importing a category imports no shape package and no FlyDSL; a shape package is imported on the first call of its key.

## What an entry provides

| Function | When the caller uses it | What it does | Returns |
|---|---|---|---|
| `<op>(...)` | Run time | Reads the shape key from its tensors and calls the shape package `Routes` names | The result; `ValueError` for an uncovered key |
| `<op>_blocker(...)` | Run time, before `<op>` | Takes **the same arguments as `<op>`** and reads host metadata only | `None` when a package serves the call and beats the path the caller serves otherwise; else the reason |
| `<op>_shapes()` | Any time | Lists the covered keys | `frozenset` |
| `prepare_<op>(...)` | Load time, only for ops that bind a weight or build state | Moves weights into the kernel's layout, builds workspaces and communicators, compiles | A `Prepared` handle, or the reason it cannot serve |

The smallest family, the clamped SiLU-mul with an MXFP8 output
([`clamp_silu_mul_mxfp8_common/host.py`](../amd_kernels/activation/clamp_silu_mul_mxfp8_common/host.py)):

```python
from amd_kernels.routes import Routes, check, first

_ROUTES = Routes("clamp_silu_mul_mxfp8", {2304: "amd_kernels.activation.clamp_silu_mul_mxfp8_i2304"})


def clamp_silu_mul_mxfp8_shapes() -> frozenset:
    return _ROUTES.shapes()


def clamp_silu_mul_mxfp8_blocker(gate_up, limit: float = 10.0, **kwargs) -> str | None:
    if gate_up.dim() != 2 or gate_up.shape[1] % 2:
        return "clamp_silu_mul_mxfp8: gate_up must be [rows, 2 * inter]"
    return first(_ROUTES.blocker(gate_up.shape[1] // 2),
                 None if str(gate_up.dtype).endswith("bfloat16") else "clamp_silu_mul_mxfp8: needs bf16 gate_up")


def clamp_silu_mul_mxfp8(gate_up, limit: float = 10.0, **kwargs):
    check(clamp_silu_mul_mxfp8_blocker(gate_up))
    return _ROUTES.package(gate_up.shape[1] // 2).clamp_silu_mul_mxfp8(gate_up, limit, **kwargs)
```

## `Routes` and `Rows`

- **`Routes(op, {key: module}, names)`** maps a shape key to the dotted name of the shape package that serves it.
  `blocker(key)` answers "no kernel for ..." in one format for an uncovered key; `package(key)` imports the package on
  first use.
- **`Rows((lo, hi), ...)`** holds the row counts at which the kernel measured faster than the path the caller serves
  otherwise. A blocker adds `Rows.blocker(op, m)` to its answer, so the caller does not keep its own row table. The op
  itself still runs outside those rows, for tests and benchmarks.

For example, the sparse MLA decode family declares `_ROWS = Rows((1, 768))` and its blocker is
`first(<shape and layout checks>, _ROWS.blocker("sparse_mla_decode", q.shape[0]))`.

## Blocker rules

1. **Same arguments as the op**, same names and order, so a caller writes `args = (...)`, then
   `<op>_blocker(*args)` and `<op>(*args)`. Arguments the blocker does not read may default to `None`; facts the
   tensors do not show (such as `keys_per_row`) are extra keyword-only arguments.
2. **Host metadata only**: shapes, dtypes, strides, devices. A blocker never reads tensor values, so it adds no GPU
   synchronization and accepts `device="meta"` tensors when a caller only wants to ask about a row count.
3. **Cheapest checks first**, combined with `first(...)`; the first reason that is not `None` wins.
4. Load-time checks without an op are named for what they check: `<thing>_layer_blocker`, `_weight_blocker`,
   `_config_blocker`, ...

## `prepare_<op>` and `Prepared` handles

An op that needs a weight in its own layout, a workspace, a communicator or a compiled set of variants gets a
`prepare_<op>`. It takes the weight **in the checkpoint's layout** (and, where the caller already holds a preshuffled
copy, uses that one instead of making another), compiles every variant the caller can hit, and returns a `Prepared`
subclass or the reason it cannot serve:

```mermaid
classDiagram
    class Prepared {
        op: str
        blocker(*args) str or None
        __call__(*args)
        try_call(*args) result or None
    }
    Prepared <|-- Mxfp8Linear
    Prepared <|-- Mxfp8GroupedGemm
    Prepared <|-- RouterTopk
    Prepared <|-- Bf16Gemm
```

The handle's `blocker` and `__call__` take the call's arguments, as `<op>_blocker` and `<op>` do; `try_call` returns
`None`, having launched nothing, when the blocker declines. Examples: `prepare_mxfp8_linear` in
[`gemm/mxfp8_common/prepared.py`](../amd_kernels/gemm/mxfp8_common/prepared.py), `prepare_router_topk` in
[`moe/router_topk_common/host.py`](../amd_kernels/moe/router_topk_common/host.py).

## How a caller uses an entry

```mermaid
sequenceDiagram
    participant C as Caller (model code)
    participant E as Op entry
    participant P as Shape package
    Note over C,E: load time
    C->>E: prepare_op(weight, scale, ...)
    E->>P: lay out the weight, compile every variant
    E-->>C: handle, or the reason (log it, keep the own path)
    Note over C,E: every step (CUDA graph capture fixes the branch)
    C->>E: handle.blocker(x)
    alt None
        C->>E: handle(x)
        E->>P: run the kernel for this key
    else a reason
        C->>C: own path (log the reason once)
    end
```

```python
from amd_kernels.gemm import prepare_mxfp8_linear      # import only where the feature is on

handle = prepare_mxfp8_linear(weight, weight_scale)    # load time
if isinstance(handle, str):                            # not served: log once, keep the own path
    handle = None

def linear(x):                                         # every step
    if handle is not None and handle.blocker(x) is None:
        return handle(x)
    return own_linear(x)
```

What a caller must keep:

- **Import `amd_kernels` only after deciding the feature is on.** Most installations do not have the package.
- **Decide on host metadata and static row counts.** Under CUDA graphs a captured batch size takes one branch.
- **Decide collectives the same way on every rank**, e.g. on the largest row count of the data-parallel group, or the
  ranks that run the kernel wait for the ones that do not.
- **Fall back, never fail, at run time**; a load-time reason turns the feature off for that layer.

vLLM's integration (per-model routes, `--kernel-config '{"amd_kernels": ...}'`) is documented in vLLM:
[docs/features/amd_kernels.md](https://github.com/vllm-project/vllm/blob/main/docs/features/amd_kernels.md).

## Adding a kernel

### A. A new shape for an existing op

This is the common case: the op and its entry exist; the kernel serves another shape.

1. **Write the shape package** `amd_kernels/<category>/<op>_<shape>/`, following the [kernel rules](../README.md):
   `kernel.py` (FlyDSL), `host.py` (launch and warm-up), `reference.py` (the torch contract), `README.md` (at most 60
   lines, per [AGENTS.md](../AGENTS.md)), and its function under the name the family calls (for the example above,
   `clamp_silu_mul_mxfp8`).
2. **Test it against its reference** in `tests/<category>/<op>_<shape>/`, on the served shapes including the CUDA
   graph padding rows, and add a graph-replay benchmark in `benchmarks/<category>/<op>_<shape>/`.
3. **Register the key** in the family's `Routes` table:

   ```python
   _ROUTES = Routes("clamp_silu_mul_mxfp8", {
       2304: "amd_kernels.activation.clamp_silu_mul_mxfp8_i2304",
       3072: "amd_kernels.activation.clamp_silu_mul_mxfp8_i3072",   # new
   })
   ```

4. **Add its rows** to the family's `Rows` if the kernel wins only at some row counts (measured against the path the
   caller serves otherwise, by graph replay).
5. **Add one line** for the package to [`amd_kernels/README.md`](../amd_kernels/README.md).

No caller changes: the next call with the new key routes to the new package.

### B. A new op

1. **Write the shape package(s)** as in A.1-A.2.
2. **Create the family** `amd_kernels/<category>/<op>_common/` with `__init__.py` (exports and `__all__`), `host.py`
   (`_ROUTES`, `<op>`, `<op>_blocker`, `<op>_shapes`, and `prepare_<op>` with a `Prepared` subclass if the op binds a
   weight or builds state) and a `README.md`.
3. **Re-export it** from the category `__init__.py`: `from . import <op>_common` and `from .<op>_common import *`,
   and add its `__all__` to the category's.
4. **Run the host-only tests** (no GPU), which check the convention for every category, and add the new entry's cases
   to the entry tests:

   ```bash
   HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_entry_convention.py \
       tests/test_op_entries.py tests/test_op_entries_prepare.py
   ```

5. **Run the family and package tests on a GPU**: `python3 -m pytest tests/<category>/<op>_<shape> -q`.

### Checklist

- [ ] The caller imports only `amd_kernels.<category>`; the new names are in the category's `__all__`.
- [ ] `<op>_blocker` takes the op's arguments and reads host metadata only.
- [ ] Measured row ranges are in `Rows` (or the shape package's tuned rows), not in the caller.
- [ ] A weight-binding op has `prepare_<op>`, which compiles every variant the caller can hit and returns a handle or
      a reason.
- [ ] A launch whose workgroups wait for ones dispatched later fits on 128 CUs, or its package sets `RESIDENT` (the
      workgroups that must be on the GPU together) and `Routes` declines it on a GPU with fewer CUs.
- [ ] The kernel matches its `reference.py`; tests cover the served shapes and the padding rows.
- [ ] `tests/test_entry_convention.py`, `tests/test_op_entries.py` and `tests/test_op_entries_prepare.py` pass.

## FAQ

**Why must a blocker take the op's arguments?** The caller passes the same tuple to both, so it cannot ask about one
call and run another; the convention test enforces it.

**Why are row ranges in the library?** They are measurements of the kernel. When a kernel is retuned, its rows change
with it, and callers pick the change up with the next release without a code change.

**When does an op need `prepare_<op>`?** When it reads a weight in a layout of its own, needs a workspace or a
communicator, or has variants that must compile before serving. A stateless op (a norm, an activation) does not.

**What should a caller do with a reason?** Log it once and run its own path. A reason at load time means the
handle is never built; a reason at run time applies to that call only.
