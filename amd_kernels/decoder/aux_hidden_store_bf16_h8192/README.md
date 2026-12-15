# Aux hidden-state store into the draft staging buffer, hidden 8192

## What it does

`dst = bf16(src)` for one target layer's fp32 residual `src` `[m, 8192]` (the aux hidden state a DSpark / DFlash
draft model reads) into `dst`, an `[m, 8192]` column slice of the draft's `[tokens, 5 * 8192]` bf16 staging buffer
(any row stride, unit column stride, 16 B aligned). Round to nearest even, bit for bit `Tensor.to(torch.bfloat16)`
(`reference.py`); the other columns are untouched. One launch; CUDA-graph safe. With it the target model writes each
aux state where the draft reads it (row offset = the micro-batch's first token, column offset = 8192 x aux index),
so the step needs neither the micro-batch concatenation of the aux states nor the draft's five-way `torch.cat`.

## Entry points

- `aux_hidden_store`: the store (eager or in a graph); the (rows per workgroup, cache modifier) config is chosen by
  row count in `host.CONFIGS`.
- `warmup_aux_hidden_store`: compiles every config; call it before graph capture.

## Performance

MI355X, graph replay, distinct inputs per call (more than the LLC), median of 10 rounds, us per call
(`benchmark_aux_store.py`). `to_bf16`: the contiguous `residual.to(bf16)` it replaces; strided: torch `copy_` into
the same slice.

| rows | 7 | 72 | 288 | 1024 | 2048 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| to_bf16 (contiguous) | 1.74 | 2.29 | 4.36 | 11.07 | 19.10 | 69.84 | 137.32 |
| torch strided copy_ | 2.39 | 3.66 | 6.04 | 12.61 | 21.07 | 72.39 | 141.93 |
| aux_hidden_store | 1.79 | 2.47 | 4.70 | 10.61 | 19.28 | 70.65 | 140.46 |
| TB/s (r+w) | 0.19 | 1.43 | 3.01 | 4.74 | 5.22 | 5.70 | 5.73 |

The aux path of a DBO prefill step of T tokens (ten `to_bf16`, six micro-batch `torch.cat`, one five-way
`torch.cat`) against ten direct stores: T 4096: 626 -> 216 us; T 16384: 2822 -> 708 us; T 32768: 5487 -> 1381 us.

## Tests

```bash
python3 -m pytest tests/decoder/aux_hidden_store_bf16_h8192 -q
python3 benchmarks/decoder/aux_hidden_store_bf16_h8192/benchmark_aux_store.py
```
