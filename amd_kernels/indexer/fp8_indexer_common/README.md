# FP8 DSA indexer entries (GLM-5.4), gfx950

## What it does
The caller-facing entries for the GLM-5.4 sparse-attention indexer on gfx950, routed by shape to the indexer shape
packages (`_ROUTES` of each module): indexer query RoPE + e4m3 quant and weight scaling (`q_rope`), indexer key
LayerNorm + RoPE + e4m3 shuffled page-cache insert (`insert`), decode paged score + per-row top-2048 (`paged`), and
prefill score + per-row top-2048 (`prefill`). Every blocker takes the op's arguments and reads host metadata only.

## Entry points
- `q_rope_fp8_quant`: bf16 queries -> `float8_e4m3fn` queries and scaled fp32 head weights.
- `indexer_k_norm_rope_insert`: keys -> 64-token preshuffled e4m3 page cache.
- `fp8_paged_score_topk`: fused decode paged score + top-2048; `paged_score_topk_prefer`, `_preallocate`,
  `_reset_counts` are the graph helpers.
- `fp8_prefill_score`, `fp8_prefill_topk`, `prefill_topk_workspace_bytes`: prefill logits and exact top-2048.

## Performance
Per-package tables: `q_rope_fp8_quant_h32_d128_rot64/README.md`,
`indexer_k_norm_rope_fp8_insert_d128_rot64_p64/README.md`, `fp8_paged_score_topk_d128_h32_top2048/README.md`,
`fp8_prefill_score_d128_h32/README.md`.

## Tests
```bash
python3 -m pytest tests/indexer/fp8_paged_score_topk_d128_h32_top2048 tests/indexer/fp8_prefill_score_d128_h32 -q
python3 -m pytest tests/indexer/q_rope_fp8_quant_h32_d128_rot64 tests/indexer/indexer_k_norm_rope_fp8_insert_d128_rot64_p64 -q
python3 -m pytest tests/test_entry_convention.py tests/test_op_entries.py -q
```
