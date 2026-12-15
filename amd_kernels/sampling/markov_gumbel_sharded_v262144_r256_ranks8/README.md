# DSpark Markov draft chain over 8 vocabulary shards, vocab 262144, Markov rank 256: one persistent launch

## What it does
The loop of vLLM's `DSparkSpeculator._sample_sequential` after the base logits (`draft_sample_method=probabilistic`,
fused bias, fp32 noise) with the draft lm_head's logits left on their vocabulary shard: per step s and request r,
`bias = bf16(w1[prev] . w2_shard^T)` (MFMA, fp32 sum, one bf16 rounding) over this rank's 32768 columns only,
`y = bf16(base + bias)` stored into this rank's cache shard [R, k, 32768] (the input of
`sampling/rejection_synthetic_sharded_v262144_ranks8`), `y / T` + vLLM's murmur3 Gumbel draw (drafting salt, seed ^
(s << 32)), the shard's argmax folded over 256 workgroups (agent-scope tagged records), then one (value, id) per
request traded with the 7 peers; every rank writes the same draft token, the next step's `prev`. `markov_w2` is read
per rank as its 16 MB shard instead of the replicated 134 MB, and the base logits are never gathered. Contract
(`reference.py`): vLLM's chain; a bias can differ from vLLM's GEMM in its last bf16 bit (sum order); tests
teacher-force `prev` and compare ids where the top-2 gap exceeds 0.1.

## Entry points
- `make_comm`: peer blocks, epoch counter and workspace of the 8-rank group (a collective).
- `markov_gumbel_sharded`: the k steps (one persistent launch; `persistent=False`: k launches) into `out` [n, k] and
  the cache shard; n <= 32 requests; graph safe; an `amd_kernels.warm_up` entry. The 256 workgroups of a launch must
  be co-resident.

## Performance
8 x MI355X, max over ranks, us per draft round (GPU time, 20 enqueued rounds; graph = a 20-round CUDA graph). vLLM =
draft lm_head `rocm_unquantized_gemm` + TP `all_gather` + k x (`markov_w1` lookup, `rocm_unquantized_gemm` against the
replicated 134 MB `markov_w2`, `gumbel_sample` with the fused bias and the replicated bf16 cache); new =
`gemm/bf16_n32768_k8192` (local shard) + this entry (one persistent launch). Same tokens as the k-launch variant.

| requests x k | 1x6 | 4x6 | 8x6 | 8x8 | 16x6 | 16x8 | 32x6 | 32x8 |
|---|---|---|---|---|---|---|---|---|
| vLLM round | 634.7 | 625.5 | 792.3 | 1024.7 | 800.7 | 1033.7 | 1033.0 | 1340.1 |
| new round (graph) | 164.5 | 165.3 | 167.0 | 193.7 | 179.6 | 214.8 | 274.4 | 335.5 |
| this entry alone | 82.1 | 82.4 | 84.4 | 109.4 | 91.7 | 121.5 | 155.4 | 205.3 |
| per step | 13.7 | 13.7 | 14.1 | 13.7 | 15.3 | 15.2 | 25.9 | 25.7 |

A step moves < 1 MB (the `w2` shard stays in registers); its ~14 us are the step's dependent round trips (token
poll, `w1` rows, records, workgroup 0's poll and fold, the hand-off, the token publish). k launches
(`persistent=False`): 102.8-227.6 us.

## Tests
- `python3 -m pytest tests/sampling/markov_gumbel_sharded_v262144_r256_ranks8 -q` (8 GPUs)
- `torchrun --nproc-per-node 8 benchmarks/sampling/markov_gumbel_sharded_v262144_r256_ranks8/benchmark_draft.py`
