# Full-attention speculative-verify entry (e4m3 K / V pages), routed by shape

## What it does

Causal attention of every request's last `query_len` positions (the verify block of speculative decoding, all
requests the same length) over its whole sequence in an e4m3 paged cache, bf16 output like q. The key (head_dim,
query heads per KV head) is read from the cache [pages, KV heads, page, 2 * head_dim] and q [rows, H, d];
(128, 8) -> `verify_fp8kv_gqa8_d128`. Above 64 requests the grouped path accepts up to 256 requests with one
KV head and 5, 7 or 9 query positions. Numerics are the package's `reference.py`. For unsupported calls,
`verify_fp8kv_blocker` returns a reason and the caller runs its own attention.

## Entry points

- `verify_decode_common.available`: gfx950 with FlyDSL importable.
- `verify_decode_common.verify_fp8kv`: the verify attention; `verify_fp8kv_blocker`, `verify_fp8kv_shapes`.

Dispatch: `_ROUTES` in `verify.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_entry_convention.py tests/test_op_entries.py
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
```
