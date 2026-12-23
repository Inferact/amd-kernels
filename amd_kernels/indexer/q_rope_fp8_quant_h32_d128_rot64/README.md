# Indexer query RoPE + e4m3 quant, 32 heads of 128, rotary 64 (gfx950)

## What it does
One launch turns the indexer's bf16 query `[rows, 32, 128]` into the FP8 operands of the GLM-5.4 paged and prefill
indexers: interleaved RoPE over the 64 dims at `rot_start` (0 for GLM-5.4; 64 for the previous layout) with
`cos_sin_cache[position]` (fp32 or bf16, `[positions, 64]`), then per-head e4m3 quant with one ue8m0 scale
`exp2(ceil(log2(max(amax, 1e-4) / 448)))`, and the fp32 head weights `bf16|fp32 weights * scale * weights_scale`.
No bf16 rounding sits between RoPE and quant. Outputs: `float8_e4m3fn [rows, 32, 128]` and `fp32 [rows, 32]`.
Contract: `reference.py`; matches to one e4m3 step where fp32 operation order differs.

## Entry points
- `q_rope_fp8_quant`: the query RoPE + quant + weight scale; outputs may be passed under graph capture.
- `supports_q_rope_fp8_quant`: whether the inputs fit (gfx950, contiguous bf16 query, 64-dim table, rot_start 0 or 64).

An entry (`amd_kernels.warm_up`): the first call per (table dtype, weight dtype, rot_start) compiles its kernel.

## Performance
One MI355X; one graph of 100 launches with distinct inputs, median of 5 x 10 replays, us per call (fp32 table).

| Rows | us |
|---|---|
| 16 | 1.98 |
| 48 | 2.47 |
| 96 | 2.53 |
| 192 | 2.75 |
| 384 | 3.38 |
| 768 | 4.51 |

## Tests
```bash
python3 -m pytest tests/indexer/q_rope_fp8_quant_h32_d128_rot64 -q  # contract, graph replay, no late compile
python3 benchmarks/indexer/q_rope_fp8_quant_h32_d128_rot64/benchmark_q_rope_fp8_quant.py
```
