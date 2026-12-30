# Prefill indexer top-512 select (DSA, gfx950)

## What it does

The select half of a DSA prefill indexer whose sparse attention takes 512 keys a query (DeepSeek-V4.1's compressed
keys): for each row of an fp32 logits tile `[rows, width]` it returns the window-relative positions of the 512 largest
logits of the row's key window `[ks, ke)`, ascending, ties to the smaller position, -1 padding rows of fewer than 512
keys. The result is exact and bit-identical to `reference.py`; two runs match. A caller that used an unordered top-k
gets the same set (up to ties at the 512th value) in a fixed order. Logits must be finite or +-inf, not NaN; the row
stride is a multiple of 4 floats.

One launch, one workgroup per row: a weighted sample of the window sets a threshold, one nontemporal read of the window
keeps the keys above it in an LDS list (and counts the keys above two more sampled thresholds), and an exact select
over the list writes the positions. A row whose list misses [512, 2048] streams once more at the counted threshold that
fits; a row all of them miss takes an exact radix over the window (four reads of it). Design: the module docstring of
`kernel.py`.

## Entry points

- `host.topk_rows`: the select for one tile of rows, into a caller-provided int32 `[rows, 512]` (row stride free).
- `host.workspace_bytes`: the scratch of a call (none).
- `available`: whether the device is gfx950 and FlyDSL imports.

No dispatch: one compiled kernel serves every row count and width (`host.py`); callers reach it through
`indexer.mxfp4_prefill_topk` (`mxfp4_indexer_common`, key `(512,)`).

## Performance

Graph replay over logits tiles larger than the LLC, one MI355X, min of 15 (us), causal windows unless noted. The
floor is a read-only kernel streaming the same windows (one workgroup per row, nontemporal 16-byte loads); TB/s is
window bytes over our time.

| rows x keys | ours | floor | TB/s | % of floor |
|---|---|---|---|---|
| 5248 x 72K | 289 | 240 | 5.1 | 83% |
| 1859 x 72K | 119 | 85 | 4.5 | 71% |
| 1024 x 72K | 66 | 47 | 4.4 | 71% |
| 256 x 72K | 26 | 13 | 2.8 | 50% |
| 1859 x 262K | 315 | 291 | 6.2 | 92% |
| 2048 x 72K, several short requests (mean window 6K) | 57 | 26 | 0.9 | 46% |

Short windows and fewer rows than workgroups in flight are latency-bound: the chain of one row (sample, stream,
select) is not hidden by other rows.

## Tests

```bash
python3 -m pytest tests/indexer/mxfp4_prefill_topk_d128_h32_top512 tests/indexer/mxfp4_indexer_common -q
python3 benchmarks/indexer/mxfp4_prefill_topk_d128_h32_top512/benchmark_topk.py
```
