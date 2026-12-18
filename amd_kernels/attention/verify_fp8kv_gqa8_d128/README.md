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
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 37.9/15.8, 56.0/25.0, 62.7/31.9, 65.4/36.4, 118.7/59.7, 219.3/108.4, 434.6/204.4 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 52.3/21.9, 59.5/28.9, 84.9/36.5, 106.9/42.4, 165.3/67.8, 304.1/117.1, 583.0/217.3 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 65.6/26.1, 72.7/26.7, 111.7/47.1, 128.3/52.4, 188.0/81.5, 357.1/151.0, 733.6/226.2 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 93.6/31.5, 74.0/32.8, 149.1/52.5, 170.6/58.1, 250.1/88.4, 475.0/160.4, 859.2/247.1 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 17.2/15.0, 24.5/15.5, 28.4/16.5, 30.9/18.6, 50.1/24.8, 73.2/38.6, 118.1/66.9 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 21.7/16.7, 27.1/19.5, 30.0/19.9, 39.4/24.2, 61.8/30.5, 98.0/44.4, 164.5/70.2 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 74.5/27.5, 110.5/39.8, 124.6/54.3, 156.8/68.1, 267.2/124.3, 542.6/229.2, 1046.2/444.9 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 105.5/32.0, 114.1/45.6, 171.9/61.6, 216.5/74.9, 350.5/136.9, 678.5/255.3, 1395.5/499.2 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
