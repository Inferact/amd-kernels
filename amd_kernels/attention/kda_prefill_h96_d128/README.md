# KDA chunked prefill, 96 heads x 128 (Kimi-K3.1, TP1)

## What it does

The whole prefill of one KDA layer of an unsharded (TP1) rank in FlyDSL (gfx950), e.g. a pipeline-parallel prefill stage:
conv1d(4) + SiLU on q / k / v with conv-state read / roll, the gate from the f_b output (`A_log`, `dt_bias`, lower bound),
q / k L2 norm and beta sigmoid, written as bf16 fragment-major chunk records; the chunked delta-rule scan over fp32
recurrent states (ragged batches, initial and conv state per sequence, final state and chunk-aligned checkpoint snapshots
written in place); the gated RMSNorm (sigmoid gate) epilogue. Contract: `reference.py` (stock numerics, fp32 state).

The kernels are those of `kda_prefill_h12_d128` with 96 heads; only the staged path (`prologue.py`, `scan.py`, `norm.py`)
runs. The one-launch path keeps every walk workgroup resident beside the prologue, and 96 heads start 8x the walk
workgroups of the 12-head layout it was sized for; forced, it matches the reference but is 1.16-1.37x slower than staged
at 256-3840 tokens, so `uses_mega` is always false.

## Entry points

- `prefill`: the prefill of one layer (an `amd_kernels.warm_up` entry); always the staged path.
- `uses_mega`: false for every batch.
- `chunk_table`: per-step chunk table, built once per step and shared by the layers.
- `chunk_scan`, `gated_norm`, `plan_groups`, `walk_states`, `chunk_outputs`: the stage launches (tests, benchmarks).

## Performance

MI355X, graph replay, inputs larger than the LLC, min of 15, us per layer call, one sequence. Kernel: `prefill`; stock:
vLLM's conv + prologue + chunk + gated norm (kda_prefill_backend=fused). Floors at the measured ceilings (read 6.5 TB/s,
write 6.0 TB/s): `io` the unavoidable HBM traffic, `+ws` with the workspace write and re-reads; MFMA at 1.98 PF.

| Tokens | kernel | stock | speedup | io floor | % | +ws floor | % | MFMA |
|---|---|---|---|---|---|---|---|---|
| 256 | 49.1 | 87.3 | 1.78x | 7.8 | 16 | 21.4 | 44 | 2.4 |
| 1024 | 123.7 | 252.4 | 2.04x | 25.5 | 21 | 80.0 | 65 | 9.7 |
| 2048 | 261.9 | 499.6 | 1.91x | 49.1 | 19 | 158.0 | 60 | 19.4 |
| 4096 | 482.1 | 971.1 | 2.01x | 96.3 | 20 | 314.1 | 65 | 38.8 |
| 8192 | 936.7 | 1806.6 | 1.93x | 190.6 | 20 | 626.3 | 67 | 77.6 |
| 16384 | 1866.9 | 3529.0 | 1.89x | 379.3 | 20 | 1250.7 | 67 | 155.2 |

Stages at 4096 tokens: conv + prologue 271.6, scan 157.4, gated norm 50.1 us (stock: conv 364.3, prologue 348.8, chunk
178.5, gated norm 73.7). At 96 heads the staged path reaches 60-67% of the workspace floor; the prologue is the largest
stage, as at 12 heads.

## Tests

```bash
python3 -m pytest tests/attention/kda_prefill_h96_d128 -q
python3 benchmarks/attention/kda_prefill_h96_d128/benchmark_prefill.py --tokens 256,1024,2048,4096,8192,16384 --stages
python3 benchmarks/attention/kda_prefill_h96_d128/benchmark_prefill.py --tokens 256,1024,2048,3840 --impl mega --no-stock
```
