# Paged FP8-KV prefill attention entry, routed by shape

## What it does

Causal prefill attention of packed new tokens (q `[T, H, d]`) over their sequences' paged e4m3 caches (prefix and the
new tokens, already inserted) into bf16 `[T, H, d]`. The key (query dtype, head_dim, query heads per KV head, page
size) is read from q and the layer's cache `[pages, KV heads, page, 2 * d]`: ("bf16", 128, 8, 32) ->
`fp8kv_prefill_bf16mfma_gqa8_d128_p32` (the served precision: bf16 queries, `q_descale=None`), ("e4m3", 128, 8, 32) ->
`fp8kv_prefill_gqa8_d128_p32` (queries the caller quantized to e4m3 with `q_descale`; FP8 Q and P are a precision
change the model's tolerance has to allow). Numerics are the package's `reference.py`; the entry returns the direct
call's bits.

Keyword-only `k_new` / `v_new` (bf16 queries only): the new tokens' own bf16 K/V `[T, 1, d]`, packed like q (any
token stride, unit dim stride, 16-byte aligned rows: e.g. the key / value slices of the qkv projection). The new tokens
then attend to these, and only the prefix (positions below KV length - new tokens) is read from the cache, as in a
causal attention over the fresh K/V merged with the cached prefix. Without them (the default, unchanged) the new
tokens' K/V are read back from the cache.

Keyword-only `seq_lens_host` (the blocker takes it too): host copies `(new tokens, KV lengths)` of every sequence (the
values of `cu_seqlens_q` and `seq_lens`), passed to the routed package, which may then plan one launch per sequence (the
bf16 package does).

Keyword-only `k_norm` (the blocker takes it too): a limit on the L2 norm of every key row. The bf16 package then skips
its softmax's overflow guard wherever the limit rules an overflow out; without it (0) every tile is checked.

## Entry points

- `fp8kv_prefill_common.fp8kv_prefill`: the attention; `fp8kv_prefill_blocker` (host checks), `fp8kv_prefill_shapes`.
- `fp8kv_prefill_common.fp8kv_prefill_warm_up`: compile the shape package's variants at load (default: bf16 queries).

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_gqa8_d128_p32/test_entry.py -q
```
