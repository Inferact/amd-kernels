# Speculative-verify attention, full context, fp8 KV, 8 query heads per KV head, head dim 128

## What it does

The verify attention of Ergo's 16 global (NoPE, full causal) layers at TP8 (8 query heads and 1 KV head per GPU) and
TEP4 (2 KV heads), `ql` = k + 1 query positions per request (7 or 9; 1..10 compile), causal inside the block, contexts
up to 300K+, 1..64 requests. `q [reqs * ql, 8 Hkv, 128]` bf16, heads packed, rows 16-byte aligned and not overlapping
(e.g. a view into a fused qkv output); cache `[pages, Hkv, page, 256]` e4m3 (128 K then 128 V bytes per token, page a
multiple of 32, viewed as 32-token kernel blocks), int32 block table and seq lens, fp32 per-tensor K / V scales.
Requests with `seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (exact K / V widened to bf16, bf16
Q and P, fp32 softmax and sums, bf16 output; cosine >= 0.99998, rel L2 <= 4e-3 vs fp64; deterministic).

Two launches. `kernel.py`: one request per workgroup (4 waves, one workgroup per CU, or 1 wave, four per CU), the
workgroups shared out in proportion to the requests' KV; the waves of a 4-wave workgroup split its range and merge
through LDS into one fp16 partial per workgroup (a single wave scales its own O); `combine.py` merges a request's
partials in workgroup order. With fewer CUs per request, `kernel_ranges.py`: the requests' 32-key chunks cut into one
equal range per CU, one partial per request a range touches, merged by `combine_ranges.py`.

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; each kernel and combine variant compiles on its first call; up to 22 MB of partials per KV
  head).

`host.py` picks the kernel, its mode and the combine width by CUs per request and KV heads per GPU.

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), 32-token pages,
us per call, each call after a 1 GiB read (its own time subtracted), as when the call sits between other kernels in
a step.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py --page 32 --isolated --reqs 1,2,3,4,8,16,32`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 34.3/14.3, 52.1/20.3, 60.4/27.6, 62.4/32.8, 120.3/57.8, 225.1/108.8, 438.5/202.3 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 49.5/16.7, 55.0/23.3, 82.9/30.7, 102.6/35.5, 163.4/59.4, 302.3/112.2, 585.7/218.2 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 62.5/21.3, 68.6/22.9, 108.0/43.7, 126.7/49.3, 192.3/79.6, 366.6/147.1, 728.1/225.3 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 90.5/25.4, 70.1/27.1, 147.9/46.0, 168.2/51.5, 249.3/81.9, 477.2/156.3, 852.0/243.2 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 14.7/10.4, 21.1/12.7, 25.7/13.5, 27.7/14.9, 46.2/20.7, 70.4/35.4, 120.1/61.0 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 19.4/12.3, 22.4/14.6, 28.1/16.1, 36.4/17.9, 58.4/24.3, 96.3/43.1, 164.2/67.2 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 72.4/23.0, 110.0/36.9, 120.4/51.0, 158.1/65.4, 279.0/121.4, 535.1/233.4, 1055.9/441.4 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 102.2/25.6, 110.9/39.5, 170.4/54.2, 214.2/66.0, 349.6/124.4, 688.6/254.3, 1420.7/499.7 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
