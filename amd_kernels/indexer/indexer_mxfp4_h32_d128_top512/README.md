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

At the decode bounds of a 1M-token model (dense 524288, source and consumer 1048576 entries), one MI355X, graph
replay of 100 distinct decode steps of the agentic context mix (`MIX_CDF`, 6 rows a request), A B B A, median us per
layer call (`benchmark_indexer.py --ctx 0 --max-ctx <bound> --no-baseline`); floor: the walk's key bytes at 8 TB/s.

| rows | 18 | 66 | 192 | 336 | 432 | 510 | 612 | 720 |
|---|---|---|---|---|---|---|---|---|
| dense | 45.5 | 85.8 | 138.1 | 215.2 | 270.0 | 317.7 | 373.4 | 431.6 |
| source | 55.2 | 83.6 | 153.5 | 238.1 | 306.8 | 355.8 | 417.9 | 476.4 |
| consumer | 25.0 | 33.3 | 53.1 | 77.0 | 91.3 | 108.1 | 126.1 | 144.5 |
| floor (source walk) | 3.0 | 12.2 | 36.9 | 65.0 | 83.7 | 98.9 | 118.7 | 139.6 |

The walk is bound by package power (1.30 kW, 2.10 GHz) and VALU. `--routes` times the selects against each other.

## Tests

```bash
python3 -m pytest tests/indexer/indexer_mxfp4_h32_d128_top512 -q
python3 benchmarks/indexer/indexer_mxfp4_h32_d128_top512/benchmark_indexer.py --mode dense|source|candidates
```
