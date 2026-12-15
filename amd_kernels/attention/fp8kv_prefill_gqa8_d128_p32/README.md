# Paged FP8-KV prefill attention, GQA 8, D128, 32-token pages

## What it does

Causal prefill attention of a chunk of new tokens over their sequence's whole paged e4m3 KV cache: the cached prefix
and the new tokens (already inserted) in one launch, no gather/dequantize copy and no LSE merge. Inputs: e4m3 queries
`[T, 8, 128]` (packed sequences, `cu_seqlens_q`), the layer's cache `[pages, 1, 32, 256]` (per token K then V, any
page stride, pages anywhere in a cache past 4 GiB), int32 block table and KV lengths, fp32 per-tensor descales. Query
`i` of a sequence with `n` new tokens and KV length `L` attends keys `0 .. L - n + i`. Output bf16 `[T, 8, 128]`.
FP8 x FP8 MFMA for QK and PV (P rounded to e4m3 per tile); contract and tolerance in `reference.py` (cosine >= 0.999,
relative L2 <= 0.03; two runs equal bit for bit).

## Entry points

- `amd_kernels.attention.fp8kv_prefill`: the attention (routed here by `fp8kv_prefill_common`); split-K chosen per
  launch from the batch, query and KV lengths (`host.plan_splits`).
- `amd_kernels.attention.fp8kv_prefill_warm_up`: compiles every variant (4 split counts x 2 rescale thresholds).
- `fp8kv_prefill_reference`: the torch contract.

## Performance

MI355X, one global layer (8 query heads, 1 KV head), cold pages (rotated over > 256 MB), graph replay, us. Served:
the path vLLM serves today for this layer (causal bf16 attention over the new tokens + per-32K-chunk
gather/dequantize + attention over the cache + merge). Ours includes the bf16 -> e4m3 query quantization.

| new tokens : prefix | 2K:0 | 2K:32K | 2K:140K | 2K:300K | 4K:140K | 8K:140K | 16K:0 | 16K:32K | 16K:140K | 16K:300K |
|---|---|---|---|---|---|---|---|---|---|---|
| ours | 34.1 | 159.0 | 612.7 | 1289.9 | 1221.0 | 2374.0 | 292.9 | 1328.8 | 4958.1 | 10480.7 |
| served | 56.4 | 615.7 | 2537.7 | 5375.3 | 2619.3 | 3978.4 | 447.8 | 2125.3 | 7862.1 | 16263.9 |
| speedup | 1.66 | 3.87 | 4.14 | 4.17 | 2.15 | 1.68 | 1.53 | 1.60 | 1.59 | 1.55 |

## Tests

```bash
python3 -m pytest tests/attention/fp8kv_prefill_gqa8_d128_p32 -q
python3 benchmarks/attention/fp8kv_prefill_gqa8_d128_p32/benchmark_fp8kv_prefill.py --baseline
```
