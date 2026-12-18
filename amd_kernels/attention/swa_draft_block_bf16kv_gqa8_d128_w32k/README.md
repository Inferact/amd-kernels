# Sliding-window draft-block attention, bf16 KV, 8 query heads per KV head, head dim 128

## What it does

The DSpark drafter's attention (Amazon-FMR/Ergo-dspark at TP8: 8 q / 1 KV head per rank, 5 sliding layers, window
32768, bf16 KV) for its query block: `ql` (<= 8; 6 or 8 served) rows per request at the end of the sequence, causal
(the draft's sliding layers) or not. `q [reqs * ql, 8, 128]` bf16; cache `[pages, 1, page, 256]` bf16 (128 K then 128 V
per token, the TRITON_ATTN layout), page a multiple of 32; int32 block table and lengths. Requests with
`seq_len < ql` (graph padding) write nothing. Contract: `reference.py` (bf16 Q/K/V exact, fp32 scores, fp32 online
softmax, bf16 P, fp32 accumulation, partials merged in a fixed order, bf16 output; cosine >= 0.99998 vs fp64).

## Entry points

- `swa_draft_block_bf16kv`: the attention of a step's draft query blocks into bf16; graph safe, deterministic. Up to
  `MERGE_MAX_REQS` requests it runs `lds_merge.py` (one request per workgroup, every CU on the step's windows, 4 waves
  merged through LDS, fp32 partials), above that `kernel.py`.
- `warmup_swa_draft_block_bf16kv`: compiles every variant up to a request count (before capture).
- `plan_splits` (`host.py`): splits per request count; `decode_reference` / `check_close`: the contract.

## Performance

One MI355X, graph replay, 5 layers on 5 distinct caches, full 32K windows (~150K contexts), 32-token pages, K/V
cold (1 GiB read between replays), us per layer incl. ~2 us of replay overhead. Baseline: vLLM `unified_attention` as
TRITON_ATTN launches it on gfx950 (split-KV scratch, 64/16 segments).

| k=6, requests | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Triton | 37.7 | 49.7 | 50.3 | 54.9 | 95.3 | 159.0 | 178.5 | 318.9 |
| this | 21.8 | 22.0 | 25.3 | 26.8 | 36.9 | 46.3 | 58.9 | 103.6 |

| k=8, requests | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Triton | 38.4 | 44.9 | 52.4 | 57.2 | 96.9 | 167.1 | 182.5 | 338.6 |
| this | 23.8 | 24.0 | 26.8 | 28.8 | 39.1 | 48.6 | 61.0 | 106.8 |

## Tests

```bash
python3 -m pytest tests/attention/swa_draft_block_bf16kv_gqa8_d128_w32k -q
python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py --k 6 [--sweep] [n ...]
```
