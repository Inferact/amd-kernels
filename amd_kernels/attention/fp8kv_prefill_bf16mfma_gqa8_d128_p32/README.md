# Paged FP8-KV prefill attention with bf16 queries, GQA 8, D128, 32-token pages

## What it does

Causal prefill attention of a chunk of new tokens over their sequence's paged e4m3 KV cache, the cached prefix and the
new tokens in one launch, no gather/dequantize copy and no LSE merge. Inputs: bf16 queries `[T, 8, 128]` (packed
sequences, `cu_seqlens_q`), the layer's cache `[pages, 1, 32, 256]` (per token K then V, any page stride, pages
anywhere in a cache past 4 GiB), int32 block table and KV lengths, fp32 per-tensor K/V descales, and optionally the new
tokens' own bf16 K/V `k_new` / `v_new` `[T, 1, 128]` (any token stride). Query `i` of a sequence with `n` new tokens
and KV length `L` attends keys `0 .. L - n + i`; with `k_new` / `v_new` the new tokens' keys and values are those bf16
values (only the prefix `0 .. L - n - 1` is read from the cache, as the served causal-plus-prefix path does), without
them they are read back from the cache. Cached K/V are converted e4m3 -> bf16 exactly (once per workgroup and tile),
QK and PV run on BF16 MFMAs with fp32 accumulation, P is rounded to bf16, the softmax is fp32 against a fixed
reference (the first tile's max). Contract and tolerance
in `reference.py` (fp64 reference; relative L2 <= 0.006, cosine >= 0.99998; two runs equal bit for bit).

`k_norm` (optional) is a limit on the L2 norm of every key row, which a model with normed keys knows from its weights.
Where it proves that no score can leave fp32's range over the reference, the tiles run unchecked; elsewhere, and always
without it, a tile whose weights sum too high is redone with the running max.

## Entry points

- `amd_kernels.attention.fp8kv_prefill`: the attention for bf16 queries (routed here by `fp8kv_prefill_common`);
  split-K chosen per launch from the batch, query and KV lengths (`host.plan_splits`); with host lengths
  (`seq_lens_host`), one launch per sequence when planned no slower (`host.plan_launches`).
- `amd_kernels.attention.fp8kv_prefill_warm_up`: compiles every variant (5 split counts, with and without `k_new`).
- `fp8kv_prefill_reference`: the torch contract.

## Performance

MI355X, one global layer (8 query heads, 1 KV head), `k_new` / `v_new` and `k_norm` given, cold pages (rotated over
> 256 MB), CUDA graph replay, median of 60 replays, us. Without `k_norm` 1-2% more. Against the cache-only call: equal
with a 140K+ prefix, +1% at 2K:32K / 16K:32K, about +1 us at 2K:0 / 4K:0 (mostly the V-image pass), +2% at 16K:0.

| new tokens : prefix | 2K:0 | 2K:32K | 2K:140K | 2K:300K | 4K:0 | 4K:140K | 8K:140K | 16K:0 | 16K:32K | 16K:140K | 16K:300K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| us | 33.5 | 234.2 | 926.6 | 1969.4 | 67.0 | 1861.8 | 3798.2 | 463.8 | 2129.2 | 7811.6 | 16406.8 |

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32 -q
python3 benchmarks/attention/fp8kv_prefill_bf16mfma_gqa8_d128_p32/benchmark_fp8kv_prefill_bf16mfma.py --new-kv --k-norm
```
