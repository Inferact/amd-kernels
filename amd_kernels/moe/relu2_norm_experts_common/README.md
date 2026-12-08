# Gate-only ReLU² MXFP4 routed-expert entries with per-expert output RMSNorm, routed by shape

## What it does

One rank's routed experts of Amazon Ergo (MXFP8 activations, MXFP4 gate-only ReLU² weights, each expert's output
RMS-normalized with its own scale before the route-weighted top-k sum), keyed by (hidden, per-rank intermediate,
top_k): (8192, 4096, 8) -> `mxfp4_relu2_norm_h8192_i4096_e32_top8`. Numerics are the package's `reference.py`.

## Entry points

- `relu2_norm_experts`: one rank's experts; `relu2_norm_experts_blocker`, `relu2_norm_experts_shapes`,
  `relu2_norm_expert_weights`, `prepare_relu2_norm_expert_weights`.

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key. Callers import the names
from the category (`amd_kernels.moe`).

## Performance

The entry adds only the dispatch (a table lookup and the host checks of `*_blocker`) in front of the routed package's
call; no new measurement. The package's README holds its kernel times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py -q   # host only
python3 -m pytest tests/moe/relu2_norm_experts_common -q
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
```
