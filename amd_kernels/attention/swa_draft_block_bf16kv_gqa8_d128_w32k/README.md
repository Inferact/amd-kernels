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
TRITON_ATTN launches it on gfx950 (split-KV scratch, 16 segments).

| k=6, requests | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Triton | 490.0 | 496.6 | 499.3 | 498.5 | 498.1 | 505.2 | 511.2 | 642.6 |
| this | 19.1 | 19.9 | 22.8 | 24.6 | 35.0 | 46.3 | 58.9 | 104.0 |

| k=8, requests | 1 | 2 | 3 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| Triton | 488.5 | 493.9 | 498.5 | 497.1 | 498.5 | 505.9 | 511.3 | 694.8 |
| this | 21.0 | 21.4 | 23.8 | 26.1 | 36.6 | 49.0 | 60.9 | 107.2 |

## Tests

```bash
python3 -m pytest tests/attention/swa_draft_block_bf16kv_gqa8_d128_w32k -q
python3 benchmarks/attention/swa_draft_block_bf16kv_gqa8_d128_w32k/benchmark_draft_block.py --page 32 --k 6 [--sweep] [n ...]
```
