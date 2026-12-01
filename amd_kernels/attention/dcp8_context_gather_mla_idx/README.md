# DCP8 context gather

## Contract

Eight gfx950 ranks push byte-preserving MLA and indexer context rows into peer workspaces. All ranks must participate in the same collective order. Indexer values and scales retain their packed page layout. Workspace allocation and teardown are collective; callers must keep buffers alive until all GPU work completes.

Caches are contiguous three-dimensional tensors, with 64 rows per index block and a multiple of 64 rows per MLA block. Tables and length vectors are int32 on the communicator device. MLA/value rows are 16-byte aligned, with four scale bytes per index row; tiled FP4 uses 64 value bytes.

The caller supplies valid block IDs, monotone query offsets and sufficient page/workspace capacity. Destination pages for each request are consecutive from its first table entry and must not overlap other requests. Metadata checks do not read GPU contents. All ranks must agree on valid inputs and empty calls before launch.

Gather and barrier calls must use one ordered stream per workspace. Warm each used row layout with valid inputs and call the barrier before capture. Close collectively before destroying the group, after dropping captured graphs; repeated close is a no-op. Borrowed workspace views become invalid on close.

## Entry points

- `DcpContextGather`: owns the IPC workspace, gathers context and synchronizes peer exchanges.
- `compile_context_push`: builds the FlyDSL gather variant selected by row layout.

## Tests

`pytest -q tests/attention/dcp8_context_gather_mla_idx/test_gather.py` checks eight ranks against a byte-exact reference, page boundaries, packed scales, repeated graph replay, invalid metadata and teardown.

`AKR_COMPILE_ONLY=1 pytest -q tests/attention/dcp8_context_gather_mla_idx/test_compile.py` compiles the three supported production layouts without launching peer writes.

## Performance

`python -m benchmarks.attention.dcp8_context_gather_mla_idx.benchmark_gather` validates outputs, then reports graph replay latency using the slowest rank. It measures gather plus its exchange barrier; it does not establish an attention throughput gain or compare against a staging collective.
