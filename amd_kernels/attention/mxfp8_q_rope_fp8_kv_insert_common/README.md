# Query projection + RoPE / e4m3 epilogue + KV insert entry, routed by shape

## What it does

The query projection of an MLA layer (decode and prefill steps) with the query RoPE + e4m3 quant in its epilogue, and
the KV RoPE + e4m3 insert into a paged cache. The key (heads, head dim, rotary dim, K) is read from `q_fp8`, the
cos / sin cache and the codes; (64, 512, 64, 1280) -> `mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280`. Numerics are
the package's `reference.py`. `_ROWS`: the row counts at which it beat the served chain (the bf16 GEMM, then
`rope_fp8_kv_insert`). The blocker also checks every tensor's dtype, rows and device (the kernel reads raw bytes).

## Entry points

- `mxfp8_q_rope_fp8_kv_insert`, `mxfp8_q_rope_fp8_kv_insert_blocker`, `mxfp8_q_rope_fp8_kv_insert_shapes`.
- `prepare_mxfp8_q_rope_fp8_kv_insert`: a checkpoint-layout weight (or its existing (16, 16) preshuffle, no copy)
  bound in the GEMM's layout, as a handle (`blocker` / `__call__` without the weight arguments).

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key. Callers import the names
from the category (`amd_kernels.attention`).

## Performance

The entry adds only the dispatch (a table lookup and the host checks of `*_blocker`) in front of the routed package's
call; the package's README holds its kernel times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_op_entries.py tests/test_op_entries_prepare.py -q   # host only
```
