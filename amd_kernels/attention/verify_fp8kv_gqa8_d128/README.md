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
a range touches, merged by `combine_ranges.py`.

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; each kernel and combine variant compiles on its first call; up to 22 MB of partials per KV
  head).

`host.py` picks the kernel, its mode and the combine width by CUs per request (thresholds measured at one KV head per
GPU); with two or more KV heads per GPU the 4-wave one-request kernel serves every request count.

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), 32-token pages,
us per call, each call after a 1 GiB read (its own time subtracted), as when the call sits between other kernels in
a step.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py --page 32 --isolated --reqs 1,2,3,4,8,16,32`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 37.8/16.6, 56.0/22.9, 62.6/28.7, 66.7/34.7, 118.5/59.8, 223.7/107.1, 433.9/203.4 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 51.8/18.1, 58.6/27.0, 84.9/33.4, 105.0/39.4, 165.4/60.7, 299.1/116.1, 579.1/219.1 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 63.8/23.5, 72.6/25.8, 109.8/45.4, 128.3/51.8, 188.6/81.5, 354.2/148.0, 724.0/223.6 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 92.3/26.5, 74.5/29.7, 146.4/47.4, 170.5/55.2, 250.3/82.1, 471.2/155.9, 851.5/244.9 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 16.8/12.8, 23.6/15.1, 27.8/16.6, 32.0/17.8, 49.1/24.4, 71.6/36.8, 117.7/62.8 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 22.0/14.9, 25.8/17.2, 30.7/19.4, 40.5/20.7, 62.2/26.6, 96.5/44.9, 165.6/67.9 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 73.5/25.7, 111.2/38.7, 125.0/53.1, 151.6/65.3, 272.5/123.2, 522.1/230.6, 1084.6/438.7 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 104.6/28.4, 113.6/41.1, 171.1/56.1, 216.1/68.0, 344.7/124.3, 685.9/249.6, 1494.1/494.3 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
