# Markov draft chain, 6 or 8 steps, vocabulary 262144, rank 256, every request of the batch in one launch

## What it does

The sequential Markov sampling of the Ergo DSpark drafter (`draft_sample_method=probabilistic`, bf16 logits, fp32
Gumbel draws, replicated draft-logits cache) for all `n` requests and k = 6 or 8 steps; the contract and numerics are
`markov_chain_gumbel_bf16_v129280_r256_s5`'s (see `reference.py`: bf16 bias with an fp32 sum, bf16 cache rows, vLLM's
murmur3 Gumbel draws bit for bit, lowest column of the maximum, token 0 for a row without a winner). 256 workgroups
(one per CU) of two 512-column tiles: tile 0's `markov_w2` rows stay in registers across the steps, tile 1's (64 MB in
all) stream every step (`kernel.py`). Needs all 256 CUs free while it runs.

## Entry points

- `markov_chain`: the chain for any request count (launches of 64 rows above that); an `amd_kernels.warm_up` entry
  (one mode per step count; the first call compiles the 16 / 32 / 64-row variants).
- `warmup_markov_chain`: the same warm-up for a step count, explicitly, before graph capture.
- `markov_chain_reference`: the whole chain in torch (the contract); `nrf_for`: the variant of a row count.

Routed by `sampling/markov_chain_common` for (262144, 256, 6 | 8); its `Rows` keep 1-16 requests.

## Performance

One MI355X, graph replay, up to 100 distinct bf16 base-logit sets per graph, median us per k-step chain. Baseline =
vLLM's per-step loop as served on ROCm: `markov_w1` embedding, the bias GEMM through `rocm_unquantized_gemm`
(wvSplitK / hipBLASLt), `gumbel_sample` with the fused bias and cache write, the token copy.

| k=6, requests | 1 | 2 | 4 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| vLLM loop | 266.6 | 305.9 | 391.5 | 310.8 | 352.4 | 376.6 | 404.9 |
| this entry | 225.2 | 233.6 | 240.0 | 252.2 | 264.7 | 280.5 | 466.9 |

| k=8, requests | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| vLLM loop | 353.0 | 519.1 | 412.1 | 504.9 | 518.6 |
| this entry | 312.2 | 302.6 | 308.6 | 330.4 | 554.8 |

Tile 1's streamed `markov_w2` bounds it: the same kernel without tile 1 takes 66 us for 6 steps at 1 and 8 requests.

## Tests

```bash
python3 -m pytest tests/sampling/markov_chain_gumbel_bf16_v262144_r256 -q
python3 benchmarks/sampling/markov_chain_gumbel_bf16_v262144_r256/benchmark_markov_chain.py --k 6 [n ...]
```
