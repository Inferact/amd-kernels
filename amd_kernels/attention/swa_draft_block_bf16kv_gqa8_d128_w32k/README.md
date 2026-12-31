# Sliding-window draft-block attention, bf16 KV, 8 query heads per KV head, head dim 128

## What it does

The DSpark drafter's attention (Amazon-FMR/Ergo-dspark: 5 sliding layers, window 32768, bf16 KV; per rank 8 q / 1 KV
head at TP8, 16 q / 2 KV heads at TP4) for its query block: `ql` (<= 8; 6 or 8 served) rows per request at the end of
the sequence, causal (the draft's sliding layers) or not. `q [reqs * ql, 8 * KV heads, 128]` bf16: query heads
`8 h .. 8 h + 7` attend KV head `h` only, so at two KV heads a step is two independent 8-query-head problems per
request over one block table and window, in one launch. Cache `[pages, KV heads, page, 256]` bf16 (128 K then 128 V
per token, the TRITON_ATTN layout) with a KV head's tokens packed (512 B apart) and any page and KV-head stride; page
a multiple of 32; int32 block table and lengths. Requests with `seq_len < ql` (graph padding) write nothing. Contract:
`reference.py` (bf16 Q/K/V exact, fp32 scores, fp32 online softmax, bf16 P, fp32 accumulation, partials merged in a
fixed order, bf16 output; cosine >= 0.99998 vs fp64). At the same launch plan each KV head's rows of the two-KV-head
build are, bit for bit, the one-KV-head build's on that head's queries and pages.

## Entry points

- `amd_kernels.attention.swa_draft_block_bf16kv` (routed by `swa_draft_block_common`, keys (8, 1, 128) and
  (16, 2, 128)) calls `swa_draft_block_bf16kv`: the attention of a step's draft query blocks into bf16; graph safe,
  deterministic.
- `amd_kernels.attention.swa_draft_block_bf16kv_warm_up` calls `warmup_swa_draft_block_bf16kv`: compiles every variant
  up to a request count (before capture).
- `plan_splits`, `plan_splits_kv2` (`host.py`): splits per request count at one and two KV heads; `decode_reference` /
  `check_close`: the contract.

Dispatch (`host.py`, by the cache's KV-head count): up to `MERGE_MAX_REQS` (`MERGE_MAX_REQS_KV2`) requests
`lds_merge.py` (one (request, KV head) per workgroup, every CU on the step's windows, 4 waves merged through LDS, fp32
partials), above that `kernel.py`. The KV-head count is a build parameter of both kernel files.

## Performance

One MI355X, graph replay, 5 layers on 5 distinct caches, full 32K windows (~150K contexts), 32-token pages, K/V
cold (1 GiB read between replays), us per layer incl. ~2 us of replay overhead. Baseline: vLLM `unified_attention` as
TRITON_ATTN launches it for the layer on gfx950 (split-KV with 16 segments up to 128 query blocks at one KV head, 64
at two; 2D above).

| 1 KV head, requests | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| k=6 Triton | 495.0 | 494.2 | 496.5 | 499.0 | 499.2 | 504.9 | 514.1 | 658.7 |
| k=6 this | 19.1 | 20.0 | 22.7 | 24.6 | 35.0 | 46.0 | 58.9 | 104.2 |
| k=8 Triton | 495.5 | 494.5 | 496.1 | 497.8 | 500.1 | 505.1 | 511.8 | 692.6 |
| k=8 this | 20.9 | 21.4 | 24.0 | 26.2 | 36.6 | 48.6 | 61.5 | 106.9 |

| 2 KV heads, requests | 1 | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 56 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| k=6 Triton | 493.7 | 501.9 | 506.6 | 582.0 | 655.2 | 1057.8 | 1072.2 | 1417.3 | 1440.4 | 1747.9 | 3105.0 | 5478.6 |
| k=6 this | 19.9 | 35.2 | 57.0 | 77.9 | 103.5 | 143.3 | 191.5 | 272.3 | 323.8 | 376.5 | 700.9 | 1431.7 |
| k=8 Triton | 490.9 | 501.2 | 513.5 | 575.8 | 682.3 | 1062.3 | 1159.6 | 1162.1 | 1528.2 | 1912.8 | 3653.0 | 6180.8 |
| k=8 this | 21.7 | 36.5 | 58.4 | 80.7 | 106.5 | 146.6 | 195.8 | 276.3 | 328.7 | 381.2 | 702.3 | 1430.5 |

## Tests

```bash
python3 -m pytest tests/attention/swa_draft_block_bf16kv_gqa8_d128_w32k tests/attention/swa_draft_block_common -q
python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py --page 32 --k 6 \
    [--kv-heads 2] [--sweep] [n ...]
```
