# fp32 vocabulary lookup + first input RMSNorm, hidden 8192

## What it does

For token ids `[m]` (int32 or int64): `residual = table[ids]` as fp32 `[m, 8192]` (bit for bit the checkpoint rows;
ids outside [0, V) give zero rows, as the masked vocabulary-parallel lookup) and
`normed = bf16((residual * rsqrt(mean(residual^2) + eps)) * weight)` with an fp32 `weight` `[8192]`, in one launch,
one workgroup per token. This is the start of a model with an fp32 residual stream and an fp32 embedding (Amazon
Ergo: V 262144): the embedding, its TP all-reduce and the first block's input norm. The rows come from a replicated
fp32 table (`VocabTable(table)`, no communication) or from the eight fp32 vocabulary shards of the TP group read in
place over xGMI (`VocabTable.map_shards`, no extra memory); neither all-reduces. Contract (`reference.py`): residual
bit for bit, normed within one bf16 ulp of the fp32 torch evaluation, deterministic.

## Entry points

- `VocabTable`: where the rows live (replicated table, or `map_shards` on every TP rank after loading, before graph
  capture; `close` is collective).
- `vocab_embed_rmsnorm`: the lookup + norm, eager or in a graph; `residual` / `out` may be the caller's buffers.
- `warmup_vocab_embed_rmsnorm`: compiles both id widths of a table; call it before graph capture.

## Performance

8 MI355X, graph replay over distinct id batches, MAX over ranks, median of 5 alternated rounds, us per call
(`benchmark_embed.py`). Stock: Inductor masked lookup in the rank's fp32 shard, all-reduce of the fp32 rows (vLLM's
custom all-reduce up to 16 MiB, else RCCL), compiled fp32 RMSNorm to bf16.

| rows | 7 | 72 | 288 | 2048 | 16384 |
|---|---|---|---|---|---|
| stock | 11.38 | 21.89 | 60.66 | 374.77 | 2721.98 |
| replicated table | 2.65 | 4.36 | 9.82 | 39.37 | 263.81 |
| mapped shards | 4.20 | 13.88 | 50.76 | 305.69 | 2319.45 |

The replicated table runs at 5.1 TB/s at 16384 rows (1.34 GB: 32 KB read, 32 KB + 16 KB written per row). The mapped
shards are bound by the xGMI read rate (7/8 of the rows are remote, ~200 GB/s per GPU at 16384 rows).

## Tests

```bash
python3 -m pytest tests/embedding/vocab_embed_rmsnorm_f32_h8192 -q    # test_peer_ranks8.py needs 8 GPUs
PYTHONPATH=. python3 benchmarks/embedding/vocab_embed_rmsnorm_f32_h8192/benchmark_embed.py   # 8 GPUs
```
