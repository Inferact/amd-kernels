# Four- or eight-rank all-reduce + Ergo sublayer boundary, hidden 8192

## What it does

`ErgoBoundaryComm.allreduce_residual_norm` fuses what an Amazon Ergo TP8 (or TP4) decode layer runs after its
row-parallel outputs: the all-reduce of the bf16 branch partial (and of the shared expert's, after an MoE layer) and the sublayer
boundary that follows, in one launch. Per row in fp32: with a shared expert,
`branch = bf16(branch + bf16(shared * rsqrt(mean(shared^2) + eps) * shared_scale))`; then
`residual_out = branch_coef * branch * rsqrt(mean(branch^2) + eps) * post_weight + residual_coef * residual` (fp32,
stored) and `next_input = bf16(residual_out * rsqrt(mean(residual_out^2) + eps) * next_weight)`. Partials bf16
`[M, 8192]`, residual and weights fp32, M 1..1024, one workgroup per row. `reference.py` is the contract: the
partials are added in rank order in fp32 and rounded once; the outputs are within one bf16 ulp (the residual within its
rounding of the branch) of the fp64 evaluation; deterministic, no atomic adds into outputs.

The exchange is that of `norm/allreduce_attnres_rmsnorm_h7168_ranks8` (module docstring of `kernel.py`), for one or
two inputs per call: nothing is registered per graph, no flags, no host work.

## Entry points

- `ErgoBoundaryComm`: the communicator, a collective on the four or eight TP ranks of its group (CPU group needed);
  128 MiB of mailboxes per rank. The rank count is a build parameter of the kernel (slices of 8192 / ranks columns).
- `ErgoBoundaryComm.allreduce_residual_norm` / `allreduce_residual_norm`: the fused call -> (residual_out, next_input).
- `ErgoBoundaryComm.close`: collective, after the last call completed.

One communicator per stream; every rank makes the same calls in the same order with the same row count. No row-count
dispatch (one workgroup per row); the two variants (with or without the shared expert) are the entry's warm-up modes.

## Performance

MI350X, 8 ranks, graphs of 8-100 distinct input sets, MAX over ranks, median of 5 alternated rounds, us per call.
Baseline: AITER's custom all-reduce of each partial, then vLLM's Triton `ergo_residual_norm`.

| M | 1 | 9 | 36 | 72 | 144 | 288 |
|---:|---:|---:|---:|---:|---:|---:|
| with the shared expert: stock | 13.5 | 18.7 | 23.1 | 31.6 | 43.8 | 70.6 |
| with the shared expert: fused | 12.8 | 14.0 | 16.0 | 21.4 | 37.2 | 76.0 |
| branch only: stock | 7.9 | 10.8 | 12.9 | 17.9 | 24.2 | 39.3 |
| branch only: fused | 9.6 | 10.9 | 12.5 | 16.1 | 25.1 | 48.6 |

The two-input call saves one all-reduce: 1.06-1.48x up to 144 rows. A single input only matches the custom all-reduce
plus the separate boundary kernel; from 288 rows the one workgroup per row loses to both.

Four ranks (same setup, `--ranks 4`):

| M | 1 | 9 | 36 | 72 | 144 | 288 |
|---:|---:|---:|---:|---:|---:|---:|
| with the shared expert: stock | 13.0 | 18.0 | 25.0 | 37.8 | 58.8 | 104.5 |
| with the shared expert: fused | 16.6 | 18.6 | 23.4 | 32.9 | 59.8 | 120.8 |
| branch only: stock | 7.7 | 10.4 | 14.0 | 20.8 | 31.8 | 56.4 |
| branch only: fused | 8.9 | 10.5 | 13.5 | 19.8 | 34.2 | 65.1 |

On four ranks the custom all-reduce is cheaper, so the fused call pays off only between about 18 and 144 rows with
the shared expert (1.07-1.15x at 36-72 rows; 0.79x at one row).

## Tests

```bash
python3 -m pytest tests/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8 -q                       # 8 GPUs (4- and 8-rank cases)
PYTHONPATH=. python3 benchmarks/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8/benchmark_allreduce.py [--shared] [--ranks 4]
```
