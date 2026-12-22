# All-reduce + Ergo sublayer boundary entry, routed by (hidden, world)

## What it does

The communicator and the call of `norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8` (the all-reduce of an Amazon
Ergo layer's row-parallel partials fused with its sublayer boundary), keyed by (hidden, world): (8192, 4) and
(8192, 8). Numerics are the package's `reference.py`.

## Entry points

- `ergo_boundary_comm`: the communicator (a collective); `ergo_boundary_comm_blocker`, `prepare_ergo_boundary_comm`.
- `comm.allreduce_residual_norm(...)`: the op, checked by `allreduce_residual_norm_blocker`, which also declines row
  counts where the stock all-reduces and the separate boundary kernel are faster (`_ROWS`, from the package README:
  8 ranks with the shared expert 1-32768 rows, branch only 4-144 and 2048-32768);
  `allreduce_residual_norm_shapes`.
- `comm.push_shared(...)`: the shared expert's down projection sent ahead of its boundary call, checked by
  `push_shared_blocker` (`_PUSH_ROWS`).

Callers import the names from the category (`amd_kernels.norm`).

## Performance

The entry adds only the dispatch in front of the package's call; the package's README holds its kernel times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py -q   # host only
python3 -m pytest tests/norm/ergo_boundary_common -q                                               # 8 GPUs (8 and 4 ranks)
python3 -m pytest tests/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8 -q                         # 8 GPUs
```
