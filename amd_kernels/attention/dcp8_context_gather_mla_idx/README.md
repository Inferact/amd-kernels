# DCP8 context gather

## Contract

Eight gfx950 ranks push byte-preserving MLA and indexer context rows into peer workspaces. All ranks must participate in the same collective order. Indexer values and scales retain their packed page layout. Workspace allocation and teardown are collective; callers must keep buffers alive until all GPU work completes.

Caches are contiguous three-dimensional tensors, with 64 rows per index block and a multiple of 64 rows per MLA block. Tables and length vectors are int32 on the communicator device. MLA/value rows are 16-byte aligned, with four scale bytes per index row; tiled FP4 uses 64 value bytes. The workspace must be smaller than 4 GiB because buffer offsets are 32-bit. The current HIP device must match the communicator for construction, use and close.

The caller supplies valid block IDs, monotone query offsets and sufficient page/workspace capacity. Destination pages for each request are consecutive from its first table entry and must not overlap other requests. Metadata checks do not read GPU contents. All ranks must agree on valid inputs and empty calls before launch.

Gather and barrier calls must use one ordered stream per workspace. Warm each used row layout with valid inputs and call the barrier before capture. Close collectively before destroying the group, after dropping captured graphs; repeated close is a no-op. Borrowed workspace views become invalid on close.

## Entry points

- `DcpContextGather`: owns the IPC workspace, gathers context and synchronizes peer exchanges.
- `compile_context_push`: builds the FlyDSL gather variant selected by row layout.

## Tests

`pytest -q tests/attention/dcp8_context_gather_mla_idx/test_gather.py` checks eight ranks against a byte-exact reference, page boundaries, packed scales, changing inputs across graph replays, a delayed rank, immediate GPU consumption without an extra barrier, invalid metadata and teardown. CI assigns this target eight GPUs.

`AKR_COMPILE_ONLY=1 pytest -q tests/attention/dcp8_context_gather_mla_idx/test_compile.py` compiles the three supported production layouts without launching peer writes.

## Performance

`python -m benchmarks.attention.dcp8_context_gather_mla_idx.benchmark_gather` compares direct gather with RCCL staging, using both torch and fused FlyDSL pack/scatter. All paths must match the byte reference in eager and graph execution. Metadata maps are prepared outside timing. Twenty paired samples alternate order; each graph contains ten calls. These are primitive timings, not model throughput gains.

8x MI355X, max-rank graph p50 in microseconds; mixed = eight requests of lengths 1/63/64/65/511/512/513/2048:

| Shape / layout | Direct | Fused staging | Staging / direct |
|---|---:|---:|---:|
| Mixed, 576B linear | 30.89 | 43.14 | 1.40 |
| Mixed, 656B linear | 33.84 | 45.15 | 1.33 |
| Mixed, 576B tiled FP4 | 33.85 | 43.50 | 1.29 |
| 4 x 32768, 576B tiled FP4 | 385.46 | 276.06 | 0.72 |
| 1 x 131072, 576B tiled FP4 | 384.97 | 276.44 | 0.72 |

Direct push loses to fused staging at the large payloads measured here. Reproduce those rows with `--lengths 32768 32768 32768 32768 --layout 576-fp4` or `--lengths 131072 --layout 576-fp4`.
