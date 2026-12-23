# MXFP4 indexer top-512 over decode rows (32 heads x 128 dims, 64 / 128-entry pages)

## What it does

For each decode row (`next_n` rows of a request, each with the context length it may see) the logits of AITER's
`paged_mxfp4_mqa_logits`, logit(t) = sum_h w_h relu(q_h . k_t) (e2m1 codes, e8m0 scales per 32 dims, exact products,
fp32 sums), and its 512 best keys, without writing the `[rows, context]` logits: positions ascending, -1 padded, ties
to the lower position, bit-identical run to run (`reference.py`: the exact fp64 selection; the kernels' sums can swap
two keys within a few ulps at the 512th rank). One walk reads each key once for all rows of a request and keeps the
maximum logit of every 8-token block; a row's 512 best keys lie in its 512 best blocks, so a select keeps a bucketed
superset of those blocks, scores their tokens again with the same arithmetic and selects exactly.
`indexer_candidate_topk` selects from a row's 2048 candidate blocks (the two-level indexer's consumer layers); the
candidate source also writes that list (newest key's block + the 2047 best by block maximum). Both can emit the sparse
attention's ragged slot lists. Bit-identical paths (the tests compare them; each kernel's docstring holds its design):
token (up to 16384 entries, `kernel_tokens`), block (bounds up to 131072 entries, steps up to 256 rows,
`kernel_select`), streaming (every other step: any row length up to the bound in one launch, three or four rows a CU,
`kernel_stream`), split candidate consumer (`kernel_cand_logits`, then `kernel_tokens` or `kernel_stream`).

Up to `MAX_ENTRIES` = 1048576 entries per row (`blocker` refuses more). `max_ctx` is the static bound of the launch and
must be at least the longest row (a longer row is truncated).
Producers: `indexer/q_rope_mxfp4_quant_h32_d128_rot64` (`q`, `q_scale`, `weights`) and the index pages of
`attention/compressor_insert_d512_idx128_rot64`; `attention/sparse_mla_decode_fp8kv_h64_d512_rot64` reads
`Ragged.slots` / `indptr` as its `extra_indices` / `extra_indptr`.

## Entry points

- `indexer_topk`: dense layer: the top-512 positions of every row; optionally the candidate list and the ragged lists.
- `indexer_candidate_topk`: the top-512 of a row among its candidate blocks, optionally the ragged lists.
- `indexer_block_scores`: the 8-token block maxima alone (a test and benchmark hook).
- `Ragged`: the ragged outputs and the attention cache's page table; `blocker`: why a layer is out of range.
- `random_inputs`, `*_reference`, `topk_matches`: the torch contract and its test inputs.

All are `amd_kernels.warm_up` entries; CUDA-graph safe once the block-maxima workspace exists (call once eagerly per row
count). Dispatch: `host.py` (path and tier by `max_ctx`, kernels by `next_n` and page size, the grid by rows).

## Performance

Dense layer (`indexer_topk` + ragged lists), one MI355X, graph replay of 100 distinct decode steps (6 rows a request,
request i of N at 0.75 + 0.25 (i + 0.5) / N of the context), A B B A, median us per call, `baseline / this (speedup)`;
baseline: vLLM's path over AITER (schedule / 4, `paged_mxfp4_mqa_logits`, `top_k_per_row_decode`, ragged lists).

| context | 18 rows | 66 | 192 | 384 | 768 |
|---|---|---|---|---|---|
| 4096 | 21.1 / 13.6 (1.55x) | 22.5 / 15.1 (1.49x) | 23.7 / 17.5 (1.36x) | 31.4 / 22.1 (1.42x) | 46.0 / 31.4 (1.46x) |
| 8192 | 22.9 / 16.8 (1.37x) | 25.1 / 19.8 (1.27x) | 28.5 / 23.1 (1.23x) | 43.8 / 33.6 (1.31x) | 67.6 / 50.3 (1.34x) |
| 16384 | 25.1 / 25.0 (1.00x) | 30.5 / 28.3 (1.08x) | 37.4 / 36.5 (1.02x) | 58.3 / 56.6 (1.03x) | 97.9 / 93.9 (1.04x) |
| 32768 | 30.7 / 27.2 (1.13x) | 37.5 / 31.2 (1.20x) | 52.0 / 44.3 (1.17x) | 86.5 / 74.8 (1.16x) | 151.0 / 133.7 (1.13x) |
| 65536 | 36.6 / 29.0 (1.26x) | 52.2 / 39.8 (1.31x) | 80.1 / 65.3 (1.23x) | 142.5 / 123.8 (1.15x) | 264.1 / 227.0 (1.16x) |
| 131072 | 43.7 / 36.1 (1.21x) | 79.6 / 56.2 (1.42x) | 142.3 / 115.7 (1.23x) | 263.4 / 215.4 (1.22x) | 504.7 / 408.8 (1.23x) |

At the decode bounds of a 1M-token model (dense 524288, source / consumer 1048576 entries, the agentic context mix
`MIX_CDF`), 18 / 66 / 192 / 432 / 720 rows: dense 1.04 / 1.04 / 1.56 / 1.30 / 1.24x, source 1.27 / 1.46 / 2.02 / 1.62 /
1.55x, consumer 1.61 / 1.61 / 1.60 / 1.86 / 1.91x. The walk is bound by package power (1.30 kW, 2.10 GHz) and VALU.

## Tests

```bash
python3 -m pytest tests/indexer/indexer_mxfp4_h32_d128_top512 -q
python3 benchmarks/indexer/indexer_mxfp4_h32_d128_top512/benchmark_indexer.py --mode dense|source|candidates
```
