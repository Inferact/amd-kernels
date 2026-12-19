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
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 36.8/15.8, 55.6/22.6, 62.4/30.5, 63.0/34.7, 117.8/59.4, 221.6/108.6, 429.4/203.6 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 51.3/19.1, 56.6/26.6, 85.3/33.0, 104.2/38.5, 163.5/63.3, 298.2/114.8, 589.1/218.0 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 65.6/24.5, 70.3/24.8, 111.6/46.0, 126.6/51.4, 188.6/80.5, 358.0/150.6, 719.4/226.9 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 91.9/27.7, 72.7/28.4, 148.9/48.6, 170.1/53.7, 249.5/82.3, 474.2/156.3, 848.0/249.5 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 17.0/13.1, 24.5/14.4, 26.5/15.8, 29.2/17.4, 48.5/23.7, 71.0/36.9, 117.7/62.9 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 22.0/13.9, 26.4/17.1, 28.9/18.6, 39.1/20.8, 60.7/27.7, 97.0/44.6, 164.5/68.7 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 74.8/25.0, 109.7/39.1, 122.5/53.0, 149.5/65.2, 269.5/121.7, 516.8/227.7, 1036.0/438.9 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 104.6/27.5, 112.7/41.1, 170.8/54.1, 217.2/69.8, 345.2/125.9, 685.5/252.5, 1468.9/491.0 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
