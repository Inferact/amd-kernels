# Sliding-window verify attention, bf16 KV, 8 query heads per KV head, head dim 128

## What it does

Attention of each request's last 1-9 query rows (a speculative verify block, or decode) over a sliding window of a
bf16 paged KV cache. Caller: Amazon Ergo's 48 sliding-window layers (window 512, RoPE applied before the cache) at
TP8: 8 query / 1 KV head per GPU, vLLM's packed layout `[pages, Hkv, page, 256]` (128 K then 128 V values per token),
32-token kernel pages (any multiple of 32), 1-32 requests of 7 (k = 6) or 9 (k = 8) rows. `q [rows, 8 Hkv, 128]` bf16
with any row stride (the q columns of the fused qkv); output contiguous bf16. Row t of request r sits at position
`seq_len - rows_r + t` and sees `p - window < k <= p` (non-causal: `k < seq_len`); graph-padding requests (`seq_len <
rows`) are not written. Contract: `reference.py` (bf16 Q / K / P, fp32 scores, softmax and sums, bf16 output;
deterministic, splits combined in split order).

## Entry points

- `amd_kernels.attention.swa_decode_bf16kv`: the attention (routed by `swa_decode_common`, key (head_dim, query heads
  per KV head) = (128, 8)); `swa_decode_bf16kv_blocker` says why a call is not served, `swa_decode_bf16kv_layer_blocker`
  checks a layer at load time. An `amd_kernels.warm_up` entry: the first call of a mode (rows, window, causal, KV
  heads, page, heads) compiles the three launch plans.

`host.plan` picks (splits, column tiles per workgroup, waves) by request count; the kernel's module docstring holds
the work split, the load path and the split combine.

## Performance

Graph replay, one decode step's metadata shared by 48 launches, each with its own KV tensor (window pages scattered,
> 256 MB in total, cold) and queries; contexts 30K-300K, page 32; us per launch (`benchmark_decode.py`).

| rows x requests (M) | 7x1 (7) | 7x2 (14) | 7x4 (28) | 7x8 (56) | 7x16 (112) | 7x32 (224) | 9x8 (72) | 9x16 (144) | 9x32 (288) |
|---|---|---|---|---|---|---|---|---|---|
| us | 5.77 | 5.86 | 6.04 | 6.29 | 7.56 | 9.47 | 6.53 | 8.11 | 10.60 |

## Tests

```bash
python3 -m pytest tests/attention/swa_decode_bf16kv_gqa8_d128 tests/attention/swa_decode_common -q
python3 benchmarks/attention/swa_decode_bf16kv_gqa8_d128/benchmark_decode.py --baseline
```
