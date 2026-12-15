# K norm + RoPE + bf16 K / V insert of every draft layer, head dim 128, rotary 128

## What it does

Turns the draft's fused context K / V projection (bf16 `[rows, layers x (K nkv | V nkv) x 128]`, any row stride
% 8) into every layer's cache in one launch: per-head RMS norm of K (fp32, weight `[layers, 128]` bf16), NeoX RoPE over
all 128 dims (halves of 64), and the K / V insert (V as given) into bf16 caches `[pages, nkv, page, 256]` (K 128 |
V 128, any page / head / token strides % 8). Caller: the Ergo DSpark draft (5 layers, 1 KV head a TP8 rank, eps
1e-12): the context rows of a prefill chunk (2K-32K) and of a decode step (requests x (k + 1)); with the token-sharded
prefill, the rows received from all ranks. Contract: `reference.py` (vLLM's eager order: norm rounded to bf16, then
RoPE in fp32 rounded once); every value within one bf16 ulp or `ROW_ATOL` of the row maximum, >= 99.9% bit-equal.
Measured: cache bytes bit-equal to vLLM's eager context store (`test_matches_vllm_context_store`).

## Entry points

- `kv_norm_rope_insert_multilayer.kv_norm_rope_insert_multilayer`: K norm + RoPE and the K / V inserts of the
  context rows into every layer's cache (one slot mapping, or one a layer; slot < 0 skips).
- `kv_norm_rope_insert_multilayer.supports_multilayer`: whether it takes these caches.
- `kv_norm_rope_insert_multilayer.capture_blocker`: why a call cannot run in the CUDA graph being captured (the first
  call of a cache set builds its pointer table and must be eager).
- `rope_blocker`: why a layer's RoPE does not fit (None: it fits).

An `amd_kernels.warm_up` entry: the first call of each (layers, KV heads, page size) compiles with slot -1 rows that
write nothing; rows, positions and slots are runtime arguments. The shape-agnostic entry is
`attention/norm_rope_insert_common` (key (128, 128)).

## Performance

One MI355X, graph of 20 calls cycling over input sets larger than the LLC, median of 50 replays, us per call. Stock:
vLLM's context store (`permute().contiguous()`, grouped `rms_norm`, `positions.repeat` + `rotary_embedding`, 5 x
`triton_reshape_and_cache_flash`: 9 launches). Floor: one `copy_` of the kv rows (same bytes read and written).

| rows | KV heads | stock us | this us | copy floor us |
|---|---|---|---|---|
| 7 / 72 / 288 (decode) | 1 | 18.6 / 19.3 / 20.6 | 2.4 / 2.4 / 2.5 | 2.3 / 2.3 / 2.4 |
| 2048 | 1 | 37.4 | 4.6 | 3.3 |
| 8192 | 1 | 89.1 | 12.8 | 10.3 |
| 32768 | 1 | 285.0 | 38.5 | 33.3 |
| 4096 (token-sharded, 8 heads) | 8 | 171.1 | 36.6 | 33.1 |

## Tests

```bash
python3 -m pytest tests/attention/norm_rope_insert_d128_rot128 -q
python3 benchmarks/attention/norm_rope_insert_d128_rot128/benchmark_norm_rope_insert.py [--nkv 8]   # needs vLLM
```
