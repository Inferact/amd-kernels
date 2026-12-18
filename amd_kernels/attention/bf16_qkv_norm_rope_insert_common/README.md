# bf16 QKV projection + q / k norm + RoPE + K / V insert entry, routed by shape

## What it does

An attention layer's prologue from its normed bf16 input in one launch: `x [M, K] @ W^T` (bf16, fp32 sums), per-head
q / k RMS norm with fp32 weights, interleaved RoPE with an fp32 cos | sin cache on sliding layers (`sliding=True`;
none on global layers), and the K / V insert into the paged cache (bf16 on sliding layers, e4m3 with fp32 scalar
scales on global layers). The key is the (N, K) of the packed weight: (1280, 8192) ->
`bf16_qkv_norm_rope_insert_n1280_k8192_d128`. Numerics are the package's `reference.py`; the entry returns the
direct call's bits.

## Entry points

- `amd_kernels.attention.bf16_qkv_norm_rope_insert`: the prologue; `bf16_qkv_norm_rope_insert_blocker` (host
  metadata only), `bf16_qkv_norm_rope_insert_shapes`.
- `amd_kernels.attention.pack_bf16_qkv_weight`: the load-time weight layout, applied once before graph capture.

Dispatch: `_ROUTES` in `host.py`; a shape package is imported on the first call of its key.

## Performance

The entry adds only the dispatch in front of the routed package's call; the package's README holds its times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/test_op_entries.py -q
python3 -m pytest tests/attention/bf16_qkv_norm_rope_insert_n1280_k8192_d128 -q
```
