# Sliding-window draft-block attention entry (bf16 K / V pages), routed by shape

## What it does

Attention of every request's last `ql` positions (the draft block of a speculative drafter, all requests the same
length, 1..8 rows; `_QL` in `host.py` lists them per key) over a sliding window of 32768 keys in a bf16 paged cache,
bf16 output like q. The key (query heads, KV heads, head_dim) is read from q [reqs * ql, H, d] and the cache [pages,
KV heads, page, 2 * head_dim]: (8, 1, 128) and (16, 2, 128), both served by `swa_draft_block_bf16kv_gqa8_d128_w32k`
(8 query heads per KV head). The cache keeps a KV head's tokens packed; its page and KV-head strides are the tensor's
(a cache with the KV heads inside a token is declined). Request count and lengths are runtime; query
length, causality and page size compile modes. Numerics are the package's `reference.py`; the entry returns the
direct call's bits. A call past the kernel's case gets a reason from `swa_draft_block_bf16kv_blocker` and the caller
runs its own attention.

## Entry points

- `swa_draft_block_common.available`: gfx950 with FlyDSL importable.
- `swa_draft_block_common.swa_draft_block_bf16kv`: the draft-block attention; `swa_draft_block_bf16kv_blocker`,
  `swa_draft_block_bf16kv_shapes`.
- `swa_draft_block_common.swa_draft_block_bf16kv_warm_up`: compiles a key's variants up to a request count and
  allocates its partials, before CUDA graph capture.

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key. `_ROWS` holds the request
counts each key was measured at.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_entry_convention.py tests/test_op_entries.py \
    tests/attention/swa_draft_block_common/test_routing.py   # host only
python3 -m pytest tests/attention/swa_draft_block_common -q
```
