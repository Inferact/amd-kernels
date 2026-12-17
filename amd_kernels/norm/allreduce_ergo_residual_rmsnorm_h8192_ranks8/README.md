# Four- or eight-rank all-reduce + Ergo sublayer boundary, hidden 8192

## What it does

`ErgoBoundaryComm.allreduce_residual_norm` fuses what an Amazon Ergo TP8 (or TP4) layer runs after its row-parallel
outputs: the all-reduce of the bf16 branch partial (and of the shared expert's, after an MoE layer) and the sublayer
boundary that follows, in one launch. Per row in fp32: with a shared expert,
`branch = bf16(branch + bf16(shared * rsqrt(mean(shared^2) + eps) * shared_scale))`; then
`residual_out = branch_coef * branch * rsqrt(mean(branch^2) + eps) * post_weight + residual_coef * residual` (fp32,
stored) and `next_input = bf16(residual_out * rsqrt(mean(residual_out^2) + eps) * next_weight)`. Partials bf16
`[M, 8192]`, residual and weights fp32, M 1..32768 (decode steps and prefill chunks). `reference.py` is the contract:
the partials are added in rank order in fp32 and rounded once; the outputs are within one bf16 ulp (the residual within
its rounding of the branch) of the fp64 evaluation; deterministic, no atomic adds into outputs.

Two-shot exchange by posted writes into mailboxes (protocol, mailbox reuse and the `combined` variant: module docstring
of `kernel.py`); from 28 rows the owner of a column slice finishes the shared-expert term before phase 2, so a third
fewer bytes travel. Nothing is registered per graph, no host work.

## Entry points

- `ErgoBoundaryComm`: the communicator, a collective on the four or eight TP ranks of its group (CPU group needed);
  32 MiB of mailboxes per rank. The rank count is a build parameter of the kernel (slices of 8192 / ranks columns).
- `ErgoBoundaryComm.allreduce_residual_norm` / `allreduce_residual_norm`: the fused call -> (residual_out, next_input).
- `ErgoBoundaryComm.close`: collective, after the last call completed.

One communicator per stream; every rank makes the same calls in the same order with the same row count. The variant
(`host.combined`) and the grid (`kernel.grid_for`) follow the row count; the warm-up modes are (ranks, shared,
combined).

## Performance

8 x MI355X, graph replay of 17-100 distinct input sets (decode) or eager event timing (prefill), MAX over ranks, median
of 5 (3) alternated rounds, us per call. Stock: vLLM's custom all-reduce of each partial (RCCL `all_reduce` from 64 MiB
a partial, as vLLM picks), then vLLM's Triton `ergo_residual_norm`.

| M | 1 | 7 | 14 | 28 | 56 | 72 | 112 | 144 | 224 | 288 | 512 | 2048 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| with the shared expert: stock | 13.1 | 17.9 | 18.7 | 20.7 | 27.2 | 31.3 | 38.0 | 43.8 | 57.6 | 71.8 | 105.7 | 413 | 1621 | 3051 |
| with the shared expert: fused | 11.7 | 12.6 | 13.1 | 14.2 | 18.4 | 20.7 | 28.0 | 34.5 | 47.4 | 56.6 | 99.8 | 327 | 1103 | 2161 |
| branch only: stock | 7.8 | 10.2 | 10.8 | 11.8 | 15.3 | 17.7 | 21.5 | 24.3 | 31.5 | 40.3 | 59.2 | 233 | 871 | 1633 |
| branch only: fused | 8.2 | 8.8 | 9.2 | 10.5 | 13.4 | 15.5 | 19.6 | 23.3 | 32.0 | 39.2 | 68.1 | 222 | 742 | 1465 |

With the shared expert the fused call wins at every measured row count (1.27-1.52x from 7 to 288 rows, 1.41x at 16K).
Prefill chunks above 16K rows, measured in vLLM's TP8 group (its all-reduce of each partial, RCCL at these sizes, + the
Triton boundary; CUDA graphs over 4 input sets, MAX over ranks, median of 5 alternated rounds), us per call:

| M | 8192 | 16384 | 16385 | 24576 | 32768 |
|---|---:|---:|---:|---:|---:|
| with the shared expert: stock | 1565 | 2998 | 3001 | 4464 | 5959 |
| with the shared expert: fused | 1088 | 2121 | 2110 | 3157 | 4190 |
| branch only: stock | 834 | 1599 | 1595 | 2380 | 3173 |
| branch only: fused | 739 | 1434 | 1429 | 2125 | 2829 |

The gain holds to the kernel's 32768 rows: 1.41-1.44x with the shared expert, 1.12x branch only.
A single input wins from 4 to 144 rows and on prefill chunks from 2048 rows; at 1-2 and 224-1024 rows the custom
all-reduce's exchange plus the separate boundary is as fast or faster. In the model the spans are narrower: branch
only is 0.91-0.97x from 144 to 2048 rows (vLLM serves it at 4-112 and >= 4096 rows), and against a stock path that
overlaps the shared all-reduce with the routed experts the post-MoE call is slower from 2048 rows (370 / 2206 us
against 301 / 1782 at 2K / 16K).

Four ranks (7 / 72 / 144 / 288 rows): with the shared expert 16.9 / 38.4 / 61.2 / 111.0 stock against 11.2 / 26.0 /
49.7 / 88.2 fused; branch only 9.9 / 21.1 / 32.8 / 58.7 against 8.2 / 19.9 / 35.5 / 59.3.

## Tests

```bash
python3 -m pytest tests/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8 -q                       # 8 GPUs (4- and 8-rank cases)
PYTHONPATH=. python3 benchmarks/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8/benchmark_allreduce.py [--shared] [--variants] [--prefill] [--ranks 4]
```
