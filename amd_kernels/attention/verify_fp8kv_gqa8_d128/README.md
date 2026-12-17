# Speculative-verify attention, full context, fp8 KV, 8 query heads per KV head, head dim 128

## What it does

The verify attention of Ergo's 16 global (NoPE, full causal) layers at TP8: 8 query heads and 1 KV head per GPU,
`ql` = k + 1 query positions per request (7 or 9; 1..10 compile), causal inside the block, contexts up to 300K+, 1..64
requests. `q [reqs * ql, 8 Hkv, 128]` bf16, heads packed, rows 16-byte aligned and not overlapping (e.g. a view
into a fused qkv output); cache `[pages, Hkv, page, 256]` e4m3 (128 K then 128 V bytes per token, page a multiple of
32, viewed as 32-token kernel blocks), int32 block table and seq lens, fp32 per-tensor K / V scales. Requests with
`seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (exact K / V widened to bf16, bf16 Q and P, fp32
softmax and sums, bf16 output; cosine >= 0.99998, rel L2 <= 4e-3 vs fp64; deterministic).

Two launches. `kernel.py`: one request per workgroup (4 waves, one workgroup per CU, or 1 wave, four per CU), the
workgroups shared out in proportion to the requests' KV; the waves of a workgroup split its range and merge through
LDS into one fp16 partial per workgroup; `combine.py` merges a request's partials in workgroup order. With fewer CUs
per request, `kernel_ranges.py`: the requests' 32-key chunks cut into one equal range per CU, one partial per request
a range touches, merged by `combine_ranges.py`. `host.py` picks the kernel, its mode and the combine width by CUs per
request (thresholds measured at one KV head per GPU).

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; each kernel and combine variant compiles on its first call; up to 22 MB of partials per KV
  head).

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), 32-token pages,
us per call, each call after a 1 GiB read (its own time subtracted), as when the call sits between other kernels in
a step.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py --page 32 --isolated --reqs 1,2,3,4,8,16,32`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 35.9/18.5, 53.9/24.9, 61.4/31.1, 62.6/37.2, 116.1/58.6, 217.2/107.5, 437.5/202.7 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 50.8/22.1, 56.7/29.3, 83.1/37.0, 104.1/42.7, 165.7/68.2, 298.2/115.7, 575.6/220.9 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 64.1/26.8, 70.6/26.4, 108.0/47.0, 125.6/53.7, 186.0/82.5, 357.6/148.2, 721.7/223.8 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 91.2/31.9, 72.3/32.4, 146.8/52.2, 168.7/59.9, 249.4/88.5, 473.3/160.7, 847.8/246.8 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 15.5/15.1, 23.1/15.8, 26.2/17.8, 27.6/19.1, 47.3/25.3, 69.2/38.1, 117.8/64.7 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 19.7/17.3, 24.6/19.6, 27.0/21.4, 38.8/23.1, 60.1/29.7, 96.1/44.7, 163.6/67.9 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 73.6/27.4, 110.5/41.5, 121.7/54.4, 152.6/68.2, 268.9/122.0, 522.5/229.2, 1077.4/437.0 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 103.4/31.2, 110.7/46.5, 170.4/61.3, 215.6/74.2, 344.4/134.3, 670.1/251.9, 1499.5/490.2 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
