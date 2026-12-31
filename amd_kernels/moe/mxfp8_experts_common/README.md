# MXFP8 x MXFP8 routed-expert entries, routed by shape

## What it does

The fused expert-parallel MoE of MXFP8 x MXFP8 experts (e4m3 weights with 1 x 32 e8m0 scales, SwiGLU
without a clamp; dispatch, both GEMMs and combine in one launch per rank, a collective), keyed by (ranks, hidden,
intermediate, top_k):
(8, 6144, 2048, 8) -> `fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8` (GLM-5.4). Numerics are the package's
`reference.py`.

## Entry points

- `mxfp8_expert_parallel`: the fused EP object (one per process); `mxfp8_expert_parallel_blocker` (decide it the same
  on every rank), `mxfp8_expert_parallel_shapes`, `prepare_mxfp8_expert_parallel`, `mxfp8_fused_ep_expert_weights` (from the
  row-major checkpoint layouts, or with `shuffled=True` AITER's MXFP8 preshuffled tensors as they are).
- The blocker declines more rows per rank than the package's measured `MAX_ROWS` (512): a caller passes the call's
  largest count as `max_tokens` and keeps no bound of its own.
- The blocker declines a GPU without 256 compute units (the launch would never end) and any SwiGLU clamp. It cannot see
  the clamp in the shapes: a caller whose model can set one passes the layer's `clamp_limit`.

Dispatch: `_FUSED_EP` in `host.py`; a shape package is imported on the first call of its key. Callers import the names
from the category (`amd_kernels.moe`).

## Performance

The entry adds only the dispatch (a table lookup and the host checks of `*_blocker`) in front of the package's call;
no new measurement. The package's README holds its kernel times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py tests/test_op_entries_prepare.py -q   # host only
python3 -m pytest tests/moe/fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 -q
```
