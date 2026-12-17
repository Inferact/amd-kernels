# Speculative-verify attention, full context, fp8 KV, 8 query heads per KV head, head dim 128

## What it does

The verify attention of Ergo's 16 global (NoPE, full causal) layers at TP8: 8 query heads and 1 KV head per GPU,
`ql` = k + 1 query positions per request (7 or 9; 1..10 compile), causal inside the block, contexts up to 300K+, 1..64
requests. `q [reqs * ql, 8 Hkv, 128]` bf16, heads packed, rows 16-byte aligned and not overlapping (e.g. a view
into a fused qkv output); cache `[pages, Hkv, page, 256]` e4m3 (128 K then 128 V bytes per token, page a multiple of
32, viewed as 32-token kernel blocks), int32 block table and seq lens, fp32 per-tensor K / V scales. Requests with
`seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (exact K / V widened to bf16, bf16 Q and P, fp32
softmax and sums, bf16 output; cosine >= 0.99998, rel L2 <= 4e-3 vs fp64; deterministic).

Two launches. Up to one request per 16 CUs (16 requests on 256 CUs) `kernel.py`: one request per workgroup, one
workgroup per CU, the CUs shared out in proportion to the requests' KV; 4 waves split a workgroup's range and merge
through LDS into one fp16 partial per workgroup; `combine.py` merges a request's partials in workgroup order. Above that
`kernel_ranges.py`: the requests' 32-key chunks cut into one equal range per CU, one partial per request a range
touches, merged by `combine_ranges.py`.

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; the first call of a query length compiles; up to 18 MB of partials per device).

`host.py` picks the kernel by request count, the grid (one workgroup per CU) and the combine tier.

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), 32-token pages,
us per call, each call after a 1 GiB read (its own time subtracted), as when the call sits between other kernels in
a step.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py --page 32 --isolated --reqs 1,2,3,4,8,16,32`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 36.8/19.5, 53.4/25.6, 61.5/30.9, 66.2/36.9, 120.4/62.0, 224.5/107.8, 437.0/207.8 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 50.8/22.2, 57.3/30.2, 83.6/38.1, 104.1/43.3, 166.1/68.2, 305.9/121.0, 587.4/215.4 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 62.8/26.7, 70.5/27.0, 108.0/47.0, 130.0/52.1, 194.6/82.2, 367.4/148.4, 732.4/233.8 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 92.0/31.6, 72.7/33.7, 149.0/53.6, 171.9/59.3, 251.2/90.8, 481.8/168.7, 850.9/239.1 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 16.6/15.6, 22.3/17.0, 25.8/18.1, 27.4/19.2, 47.1/26.3, 72.0/38.4, 120.4/64.2 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 20.4/16.8, 22.9/20.3, 28.4/21.8, 38.8/23.9, 59.9/30.9, 97.2/43.6, 163.8/69.3 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 74.0/28.8, 109.6/40.4, 122.4/55.4, 157.7/67.7, 279.0/121.8, 532.9/235.5, 1055.0/449.5 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 103.8/32.8, 112.7/45.8, 171.9/63.8, 216.5/76.1, 349.9/138.9, 683.0/262.4, 1401.0/491.3 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
