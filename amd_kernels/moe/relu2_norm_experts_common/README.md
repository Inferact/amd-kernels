# Gate-only ReLU² MXFP4 routed-expert entries with per-expert output RMSNorm, routed by shape

## What it does

One rank's routed experts of Amazon Ergo (MXFP8 activations, MXFP4 gate-only ReLU² weights, each expert's output
RMS-normalized with its own scale before the route-weighted top-k sum), keyed by (hidden, per-rank intermediate,
top_k): (8192, 4096, 8) -> `mxfp4_relu2_norm_h8192_i4096_e32_top8`; and the fused expert-parallel MoE of the same
experts (dispatch, both GEMMs and the normalizing combine in one launch per rank, a collective) keyed by (ranks,
hidden, intermediate, top_k): (2 / 4 / 8, 8192, 4096, 8) -> `fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8`;
and the GEMM1 of a tensor-parallel rank that holds a column slice of every expert's W1 (GEMM1 + ReLU² + MXFP8 quant,
route-major rows), keyed by (hidden, columns, top_k): (8192, 512 / 1024, 8), and its GEMM2 over a row slice of every
expert's W2 (unnormalized route-major bf16 rows, from the intermediate as rows or as an all-gather's K blocks), keyed
by (intermediate, columns, top_k): (4096, 1024 / 2048, 8) -> `mxfp4_relu2_norm_h8192_i4096_e32_top8`; and a TP4 / TP8
group's whole chain for 1-64-token steps (the sort, both GEMMs and the normalizing combine with every exchange inside,
a collective), keyed by (ranks, hidden, intermediate, top_k): (4 / 8, 8192, 4096, 8) -> the same package. Numerics
are the packages' `reference.py`.

## Entry points

- `relu2_norm_experts`: one rank's experts; `relu2_norm_experts_blocker`, `relu2_norm_experts_shapes`,
  `relu2_norm_expert_weights`, `prepare_relu2_norm_expert_weights`.
- `relu2_norm_expert_parallel`: the fused EP object (one per process); `relu2_norm_expert_parallel_blocker` (decide it
  the same on every rank), `relu2_norm_expert_parallel_shapes`, `prepare_relu2_norm_expert_parallel`.
- `relu2_gemm1_mxfp8`: a TP rank's stage 1 from MXFP8 rows and `topk_ids`; `relu2_gemm1_mxfp8_blocker`,
  `relu2_gemm1_mxfp8_shapes`.
- `relu2_gemm2_mxfp8`: a TP rank's stage 2 from the MXFP8 intermediate (`[routes, I]` rows or the `[tp, routes, I /
  tp]` K blocks of an all-gather's slots, picked by the tensors' rank) and `topk_ids`; `relu2_gemm2_mxfp8_blocker`,
  `relu2_gemm2_mxfp8_shapes`.
- `relu2_norm_tensor_parallel`: the TP fused object (one per process, a collective; `deadline_s`);
  `relu2_norm_tensor_parallel_blocker` (with `rows`: a step; decide it the same on every rank),
  `relu2_norm_tensor_parallel_shapes`, `prepare_relu2_norm_tensor_parallel`.

Dispatch: `_ROUTES`, `_FUSED_EP`, `_TP_GEMM1` (with `_TP_GEMM1_ROWS`), `_TP_GEMM2` (with `_TP_GEMM2_ROWS`),
`_TP_FUSED` (with `_TP_FUSED_ROWS`) in `host.py`; a shape package is imported on the first call of its key. Callers
import the names from the category (`amd_kernels.moe`).

## Performance

The entry adds only the dispatch (a table lookup and the host checks of `*_blocker`) in front of the routed package's
call; no new measurement. The package's README holds its kernel times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py -q   # host only
python3 -m pytest tests/moe/relu2_norm_experts_common -q
python3 -m pytest tests/moe/mxfp4_relu2_norm_h8192_i4096_e32_top8 -q
```
