# FP8 paged index scorer + per-row top-2048, head dim 128, 32 heads (gfx950)

## What it does
The GLM-5.4 decode indexer's paged MQA score and per-row top-2048 in one launch; the fp32 logits `[rows, width]` are
never stored. Queries `float8_e4m3fn [rows, 32, 128]` with fp32 head weights that already include the query scale,
softmax scale and `n_heads ** -0.5`; index pages `[pages, 64, 132]` uint8 (16x16 shuffled e4m3 keys in bytes 0..8191,
64 fp32 scales in bytes 8192..8447); block table; causal `row_ends`; 1 - 8 rows a sequence (DFlash `next_n=8`), <= 256 rows,
<= 131072 keys a rank. Output: per row the 2048 best keys, unordered (`-1` / `-inf` past the live keys). The logits
match `reference.py` within 2e-3 of `max(|logit|, 1)` and the selection is exact. Chunk workgroups (`lists.py`) score
into LDS and keep each row's top list; merge workgroups (`merge.py`, one a row) wait on the sequence's ready count and
select the top 2048. Protocol: `fused.py`.

## Entry points
- `fp8_paged_score_topk`: the fused scorer + top-2048, an `amd_kernels.warm_up` entry, CUDA-graph safe; `uniform=True`
  when every sequence has `max_query_len` rows; scratch a device and stream.
- `host.set_scratch_rows`, `host.release_scratch`: the rows of the scratch sets created from then on, and dropping the
  sets of streams that no longer call.
- `prefer_fused`: the measured gate: at most 8 sequences and at most 65536 keys wins over the unfused path.
- `supports_cache`: the index cache layout check.

## Performance
Graph replay, 24 inputs over a 1 GiB index-page pool, min of 15 rounds x 5 replays, one MI355X, us per call.

| Sequences x rows | Keys a rank | us |
|---|---|---|
| 2 x 6 | 15360 / 20480 / 94208 | 26.2 / 25.2 / 52.9 |
| 3 x 4 | 8192 / 32768 / 94208 | 24.3 / 33.4 / 52.4 |
| 8 x 5 | 16384 | 40.8 |
| 13 x 5 | 32768 / 65536 | 61.6 / 96.9 |
| 20 x 4 | 32768 | 68.6 |
| 48 x 4 | 8192 / 16384 | 59.8 / 70.0 |
| 8 x 4 | 94208 | 71.2 |

## Tests
```bash
python3 -m pytest tests/indexer/fp8_paged_score_topk_d128_h32_top2048 -q  # shapes, ladder, hot / tied, streams, warm-up
python3 benchmarks/indexer/fp8_paged_score_topk_d128_h32_top2048/benchmark_score_topk.py [--quick]
```
