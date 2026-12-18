# DCP8 context gather

## Contract

Eight gfx950 ranks push byte-preserving MLA and indexer context rows into peer workspaces. Pass an explicit eight-rank group with Gloo for CPU collectives. The group may also register a GPU backend. All ranks must participate in the same collective order. Indexer values and scales retain their packed page layout. Workspace allocation and teardown are collective; callers must keep buffers alive until all GPU work completes.

Caches are three-dimensional tensors with packed rows and non-overlapping page strides. Cache addresses and page strides must be 4-byte aligned. Padding between pages is supported. Index blocks have 64 rows and MLA blocks a multiple of 64 rows. Tables and length vectors are int32 on the communicator device. MLA/value rows are 16-byte aligned, with four scale bytes per index row; tiled FP4 uses 64 value bytes. The workspace must be smaller than 4 GiB because buffer offsets are 32-bit. The current HIP device must match the communicator for construction, use and close.

The caller supplies valid block IDs, monotone query offsets and sufficient page/workspace capacity. Destination pages for each request are consecutive from its first table entry and must not overlap other requests. Metadata checks do not read GPU contents. All ranks must agree on valid inputs and empty calls before launch.

Gather and barrier calls must use one ordered stream per workspace. Warm each used row layout with valid inputs and call the barrier before capture. Close collectively before destroying the group, after dropping captured graphs; repeated close is a no-op. Borrowed workspace views become invalid on close.

## Entry points

- `DcpContextGather`: owns the IPC workspace, gathers context and synchronizes peer exchanges.
- `compile_context_push`: builds the FlyDSL gather variant selected by row layout.

## Tests

`pytest -q tests/attention/dcp8_context_gather_mla_idx/test_gather.py` checks eight ranks against a byte-exact reference, padded page strides, page boundaries, packed scales, changing inputs across graph replays, a delayed rank, immediate GPU consumption without an extra barrier, invalid metadata and teardown. CI assigns this target eight GPUs.

`AKR_COMPILE_ONLY=1 pytest -q tests/attention/dcp8_context_gather_mla_idx/test_compile.py` compiles all four combinations of 576/656-byte MLA rows and linear FP8 or tiled FP4 index layouts with synchronization both enabled and disabled.

## Performance

`python -m benchmarks.attention.dcp8_context_gather_mla_idx.benchmark_gather` times the installed gather against byte-exact eager and graph checks. Use the same fixture and runtime with each pinned source checkout for A/B. It does not construct a replacement gather implementation. Twenty samples each replay ten calls; buffers and metadata are hot and fixed. These are primitive timings, not model throughput gains.

`--lengths 18432 --query-lengths 4096 --layout 576-fp4` specifies total sequence and new-token lengths separately. `656-fp4` selects the larger MLA record. Explicit lengths default to up to eight query tokens each.

8x MI355X, max-rank p50 microseconds, sequential same-node A/B against the frozen production gather:

| Shape / layout | Production baseline | This kernel |
|---|---:|---:|
| 18432 / 4096 query, 576B FP4 | 52.51 | 51.83 |
| Eight mixed requests, 576B FP4 | 21.35 | 20.48 |
| 4 x 32768, 576B FP4 | 306.23 | 305.63 |
| 1 x 131072, 576B FP4 | 305.98 | 305.76 |

These sequential measurements show comparable primitive performance; they do not establish a model-level speedup.
