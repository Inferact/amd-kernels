# FFN launch entry, routed by shape

## What it does

A decode layer's FFN half in one launch per tensor-parallel rank: attention all-reduce, residual, RMSNorm, router,
routed and shared experts, final all-reduce. Keyed by (hidden, a rank's intermediate columns, experts, top k, world):
(6144, 256, 256, 8, 8) -> `ffn_mxfp8_h6144_i256_e256_top8` (GLM-5.4 TP8). Numerics are the package's `reference.py`.

## Entry points

- `prepare_ffn_launch_state` (`ffn_launch_state`, `_blocker`): a rank's state for all layers, or the reason.
- `prepare_ffn_launch_weights` (`ffn_launch_weights`, `_blocker`): one layer's weights, or the reason. The experts
  compute `silu(gate) * up` without a clamp and the tensors do not show one: a caller whose model can set a SwiGLU clamp
  passes the layer's `clamp_limit`, and any limit is declined.
- `ffn_launch`, `ffn_launch_blocker`, `ffn_launch_shapes`: one layer's launch.

```python
from amd_kernels.moe import ffn_launch, prepare_ffn_launch_state, prepare_ffn_launch_weights

state = prepare_ffn_launch_state(device, cpu_group, rank, hidden=6144, intermediate=256, experts=256, top_k=8)
weights = [prepare_ffn_launch_weights(state, w_gate=..., bias=..., w13=..., w13s=..., w2=..., w2s=...,
                                      shared=(gate_up, gate_up_scale, down, down_scale), post_norm=...) for _ in layers]
state.step_begin()                                  # every forward, inside the captured graph
for i, w in enumerate(weights):
    partial = attention(i, stream)                  # this rank's attention output before its all-reduce
    stream = ffn_launch(state, w, partial, stream, slot=i)
```

The first `ffn_launch` compiles every row count; make it outside graph capture. Check `state.failed()` after a step.
A reason holds for one rank only: the ranks must agree (an all-reduce of "served") before any of them launches, or the
others wait for the one that declined. The state raises on every rank when the ranks cannot map each other's memory.

## Performance

The entry adds only the dispatch in front of the package's launch; the package's README holds its times.

## Tests

```bash
HIP_VISIBLE_DEVICES= python3 -m pytest tests/moe/ffn_launch_common -q   # host only
```
