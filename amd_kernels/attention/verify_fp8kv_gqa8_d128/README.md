# Speculative-verify attention, full context, fp8 KV, 8 query heads per KV head, head dim 128

## What it does

The verify attention of Ergo's 16 global (NoPE, full causal) layers at TP8: 8 query heads and 1 KV head per GPU,
`ql` = k + 1 query positions per request (7 or 9; 1..10 compile), causal inside the block, contexts up to 300K+, 1..64
requests. `q [reqs * ql, 8 Hkv, 128]` bf16, heads packed, rows 16-byte aligned and not overlapping (e.g. a view
into a fused qkv output); cache `[pages, Hkv, page, 256]` e4m3 (128 K then 128 V bytes per token, page a multiple of
32, viewed as 32-token kernel blocks), int32 block table and seq lens, fp32 per-tensor K / V scales. Requests with
`seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (exact K / V widened to bf16, bf16 Q and P, fp32
softmax and sums, bf16 output; cosine >= 0.99998, rel L2 <= 4e-3 vs fp64; deterministic).

Two launches. Up to 3 requests `kernel.py`: one request per workgroup, one workgroup per CU, the CUs shared out in
proportion to the requests' KV; 4 waves split a workgroup's range and merge through LDS into one fp16 partial per
workgroup; `combine.py` merges a request's partials in workgroup order. Above that `kernel_ranges.py`: the requests'
32-key chunks cut into one equal range per CU, one partial per request a range touches, merged by `combine_ranges.py`.

## Entry points

- `verify_fp8kv`: the attention of a step's verify blocks into bf16 (graph-capturable: grid and scratch depend on the
  request count only; the first call of a query length compiles; up to 18 MB of partials per device).

`host.py` picks the kernel by request count, the grid (one workgroup per CU) and the combine tier.

## Performance

MI355X, CUDA-graph replay (50 replays, median), KV cold (>= 1.5 GiB of distinct pages per replay), 32-token pages,
us per call.
Baseline: the path vLLM serves today for this layer (paged attention over the e4m3 cache with fp8 descales).
`benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py --page 32 --reqs 1,2,3,4,8,16,32`.

| contexts | ql | requests -> baseline / new us |
|---|---|---|
| 128K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 37.7/22.1, 55.0/26.7, 62.0/33.3, 67.5/40.9, 124.4/65.0, 235.3/117.5, 453.8/214.5 |
| 128K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 52.2/25.5, 56.0/30.7, 84.2/39.1, 104.1/45.3, 169.7/72.8, 322.0/136.2, 604.6/251.5 |
| 30K..300K | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 64.9/28.7, 71.6/29.0, 111.5/49.5, 129.2/62.9, 192.1/91.4, 365.9/157.3, 725.9/236.2 |
| 30K..300K | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 92.1/32.4, 72.5/32.7, 147.9/57.4, 169.3/73.0, 250.0/101.7, 470.9/188.3, 846.1/272.0 |
| 32K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 18.0/18.4, 23.1/18.8, 26.3/19.7, 27.3/23.6, 47.3/28.2, 74.5/40.4, 124.0/65.0 |
| 32K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 22.4/20.8, 24.4/21.4, 27.4/22.4, 39.4/26.2, 60.7/31.4, 96.6/45.6, 168.7/76.5 |
| 300K each | 7 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 73.6/29.5, 109.3/42.5, 123.9/57.6, 159.2/72.6, 282.3/130.0, 524.3/249.1, 1049.6/459.8 |
| 300K each | 9 | 1 / 2 / 3 / 4 / 8 / 16 / 32 -> 104.6/33.0, 111.0/49.4, 169.7/67.8, 215.0/83.0, 363.3/149.9, 700.2/288.6, 1484.2/536.0 |

## Tests

```bash
python3 -m pytest tests/attention/verify_fp8kv_gqa8_d128 -q
python3 benchmarks/attention/verify_fp8kv_gqa8_d128/benchmark_verify.py
```
