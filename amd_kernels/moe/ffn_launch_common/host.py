# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""A decode layer's FFN half in one launch per tensor-parallel rank (attention all-reduce, residual, RMSNorm, router,
routed and shared experts, final all-reduce), routed by (hidden, a rank's intermediate columns, experts, top k, world
size). A rank builds one state per key and one weights object per layer; the launches route by the state."""
import torch
import torch.distributed as dist

from amd_kernels import routes
from amd_kernels.routes import Routes, check, first, prepare

_NAMES = ("hidden", "intermediate", "experts", "top_k", "world")
_ROUTES = Routes("ffn_launch", {(6144, 256, 256, 8, 8): "amd_kernels.moe.ffn_mxfp8_h6144_i256_e256_top8"}, _NAMES)
_STATE = Routes("ffn_launch_state", _ROUTES.hosts, _NAMES)
_OP = _ROUTES.op
SLOTS = 256  # launches a step


def ffn_launch_shapes() -> frozenset:
    return _ROUTES.shapes()


def ffn_launch_state_blocker(device, group, rank, *, hidden, intermediate, experts, top_k) -> str | None:
    if not routes.available():
        return f"{_STATE.op}: needs gfx950 with FlyDSL"
    key = (hidden, intermediate, experts, top_k, dist.get_world_size(group))
    reason = _STATE.blocker(key)
    if reason is not None:
        return reason
    cus, needs = torch.cuda.get_device_properties(device).multi_processor_count, _STATE.package(key).host.BLOCKS
    return None if cus == needs else f"{_STATE.op}: {cus} compute units (needs {needs})"


def ffn_launch_state(device, group, rank, *, hidden, intermediate, experts, top_k):
    """A rank's state for all launches (scratch, epoch, health words, peer memory). Collective over ``group``, a CPU
    group. ``.step_begin()`` once a forward before its first launch, in the captured graph; ``.failed()`` /
    ``.failures()`` after a step; ``.close()`` once no rank can still launch."""
    world = dist.get_world_size(group)
    return _STATE.package((hidden, intermediate, experts, top_k, world)).FfnState(device, rank, tp=world, group=group)


def prepare_ffn_launch_state(device, group, rank, *, hidden, intermediate, experts, top_k):
    """The state, or the reason no kernel serves this key on this GPU. Raises on every rank when the ranks cannot map
    each other's memory."""
    key = {"hidden": hidden, "intermediate": intermediate, "experts": experts, "top_k": top_k}
    return prepare(ffn_launch_state_blocker(device, group, rank, **key),
                   lambda: ffn_launch_state(device, group, rank, **key))


def _host(state):
    key = _ROUTES.owner(type(state))
    return None if key is None else _ROUTES.package(key)


def _not_owned(state) -> str:
    return f"{_OP}: no kernel for a {type(state).__qualname__} (covered: {sorted(_ROUTES.hosts)})"


def ffn_launch_weights_blocker(state, *, w_gate, bias, w13, w13s, w2, w2s, shared, post_norm,
                               clamp_limit=None) -> str | None:
    """``clamp_limit``: the layer's SwiGLU clamp. The experts compute ``silu(gate) * up`` without one, so any limit is
    declined; the tensors do not show it, so a caller whose model can set one must pass it."""
    host = _host(state)
    if host is None:
        return _not_owned(state)
    if shared is None or post_norm is None:
        return f"{_OP}: needs the shared expert and the post-attention norm"
    if clamp_limit is not None:
        return f"{_OP}: SwiGLU clamp {clamp_limit} (the experts do not clamp)"
    reason = host.unsupported_reason(w_gate.device, w_gate=w_gate, bias=bias, w13=w13, w13s=w13s, w2=w2, w2s=w2s,
                                     shared=shared, post_norm=post_norm)
    return None if reason is None else f"{_OP}: {reason}"


def ffn_launch_weights(state, *, w_gate, bias, w13, w13s, w2, w2s, shared, post_norm, clamp_limit=None):
    """One layer's weights. ``w13`` .. ``w2s``: the routed experts in AITER's shuffled MXFP8 layout, used in place.
    ``shared``: the shared expert's row-major (gate | up, its e8m0, down, its e8m0), copied into that layout.
    ``clamp_limit``: as in ``ffn_launch_weights_blocker``."""
    check(ffn_launch_weights_blocker(state, w_gate=w_gate, bias=bias, w13=w13, w13s=w13s, w2=w2, w2s=w2s,
                                     shared=shared, post_norm=post_norm, clamp_limit=clamp_limit))
    host = _host(state)
    return host.FfnWeights(w_gate, bias, w13, w13s, w2, w2s, host.shuffle_shared(*shared), post_norm)


def prepare_ffn_launch_weights(state, *, w_gate, bias, w13, w13s, w2, w2s, shared, post_norm, clamp_limit=None):
    """The weights, or the reason the kernel cannot take them. The ranks must agree before any of them launches: a rank
    that declines leaves the others waiting."""
    w = {"w_gate": w_gate, "bias": bias, "w13": w13, "w13s": w13s, "w2": w2, "w2s": w2s, "shared": shared,
         "post_norm": post_norm, "clamp_limit": clamp_limit}
    return prepare(ffn_launch_weights_blocker(state, **w), lambda: ffn_launch_weights(state, **w))


def _rows_blocker(host, tensors) -> str | None:
    residual = tensors["residual"]
    if residual.ndim != 2 or not 1 <= residual.shape[0] <= host.MAX_S:
        return f"{_OP}: residual {tuple(residual.shape)} (the kernel takes 1..{host.MAX_S} rows)"
    for name, t in tensors.items():
        if t.shape != (residual.shape[0], host.H) or t.dtype != torch.bfloat16 or not t.is_contiguous():
            return f"{_OP}: {name} must be contiguous bf16 [{residual.shape[0]}, {host.H}]"
    return None


def ffn_launch_blocker(state, weights, attn_partial, residual, *, slot, out=None, route_scale=2.5,
                       eps=1e-5) -> str | None:
    host = _host(state)
    if host is None:
        return _not_owned(state)
    tensors = {"attn_partial": attn_partial, "residual": residual, **({} if out is None else {"out": out})}
    return first(
        None if 0 <= slot < SLOTS else f"{_OP}: slot {slot} (0..{SLOTS - 1})",
        None if isinstance(weights, host.FfnWeights) else f"{_OP}: weights must come from ffn_launch_weights",
        None if out is not attn_partial and out is not residual else f"{_OP}: out must not be an input",
        _rows_blocker(host, tensors))


def ffn_launch(state, weights, attn_partial, residual, *, slot, out=None, route_scale=2.5, eps=1e-5):
    """The stream after the layer's FFN half, bf16 [S, hidden], equal on every rank: h = residual + the ranks' summed
    ``attn_partial``; h + the ranks' summed MoE output of norm(h). Every rank launches the same slots with the same
    rows in the same order; ``slot`` is the launch's place in the forward, used once a forward."""
    check(ffn_launch_blocker(state, weights, attn_partial, residual, slot=slot, out=out))
    return _host(state).ffn_launch(state, weights, attn_partial, residual, slot=slot, out=out, route_scale=route_scale,
                                   eps=eps)
