# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host side of the FFN launch: the per-rank state, the weights and the calls."""

from dataclasses import dataclass

import torch
from amd_kernels import warm_up
from amd_kernels.common.mono.debug import given_up_waits
from amd_kernels.common.mono.plan import BLOCKS, HEALTH_WORDS

from . import kernel as K
from .kernel import Build, build
from .stages import E, H, MAX_S, REGIONS, RI

__all__ = ["FfnState", "FfnWeights", "ffn", "ffn_launch", "ffn_routed", "shuffle_shared", "unsupported_reason",
           "Build", "H", "MAX_S"]


def _run_compiled(launcher, *args) -> None:
    import flydsl.compiler as flyc
    from flydsl.utils import env

    if env.compile.compile_only:
        flyc.compile(launcher, *args)
        return
    compiled = getattr(launcher, "_cf", None)
    if compiled is None:
        compiled = launcher._cf = flyc.compile(launcher, *args)
        return
    compiled(*args)


@dataclass
class FfnWeights:
    """One layer's tensors on this rank. ``w13`` .. ``w2s`` and ``shared`` (the shared expert's four, E = 1): AITER's
    shuffled MXFP8 layout. ``post_norm`` bf16 [H]: the post-attention RMSNorm (``ffn`` only)."""

    w_gate: torch.Tensor
    bias: torch.Tensor
    w13: torch.Tensor
    w13s: torch.Tensor
    w2: torch.Tensor
    w2s: torch.Tensor
    shared: tuple | None = None
    post_norm: torch.Tensor | None = None


def shuffle_shared(gate_up, gate_up_scale, down, down_scale) -> tuple:
    """The shared expert's row-major e4m3 [2 I, H] / [H, I] and e8m0 [.., K / 32] in the experts' layout."""
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    w13, s13, w2, s2 = (t.view(torch.uint8) for t in (gate_up, gate_up_scale, down, down_scale))
    return (shuffle_weight(w13[None].clone(), is_guinterleave=True, gate_up=True).contiguous(),
            shuffle_scale(s13.clone(), 1, is_guinterleave=True, gate_up=True).contiguous(),
            shuffle_weight(w2[None].clone(), is_guinterleave=True, gate_up=False).contiguous(),
            shuffle_scale(s2.clone()).contiguous())  # fmt: skip


class FfnState:
    """A rank's scratch, epoch and health words, shared by all launches of a step. ``tp`` > 1: collective over the TP
    group (``group``: its CPU group), every rank at the same point; the health words then lie in peer memory."""

    def __init__(self, device, rank: int = 0, extra_scratch: int = 0, *, tp: int = 1, group=None):
        self.rank, self.tp, self.group = rank, tp, group
        self.compiled = set()  # the modes every rank has compiled (``ffn_launch``)
        self.scratch = torch.zeros(K.scratch_bytes() + extra_scratch, dtype=torch.uint8, device=device)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.peers = self.peer_table = None
        if tp == 1:
            self.health = torch.zeros(HEALTH_WORDS, dtype=torch.int32, device=device)
            self.flags = torch.zeros(8, dtype=torch.int32, device=device)
            self.alarm = self.flags.data_ptr() + 4 * rank
            return
        from amd_kernels.common.mono.peer import PeerBuffer

        self.peers = PeerBuffer(K.peer_bytes(tp), group, rank, tp, device)
        self.peers.bytes.zero_()
        torch.cuda.synchronize(device)
        torch.distributed.barrier(group=group)  # no rank launches before every buffer is zero
        at = K.HEALTH_AT
        self.health = self.peers.bytes[at : at + 4 * HEALTH_WORDS].view(torch.int32)
        self.flags = self.peers.bytes[: 4 * tp].view(torch.int32)
        self.peer_table = self.peers.addresses
        self.alarm = self.peers.host_addresses[0] + 4 * rank

    def close(self) -> None:
        """Only once no rank's launch can still run."""
        if self.peers is not None:
            self.health = self.flags = None
            self.peers.close()

    def step_begin(self) -> None:
        """Once a forward, before its first launch, on the launches' stream (a CUDA graph captures it)."""
        self.epoch.add_(1)

    def failed(self) -> bool:
        """After any launch, on its stream. A rank whose wait gives up sets its word in rank 0's ``flags`` before it
        stores anything that depends on that wait: rank 0 holds no wrong result while both are clear. The other ranks'
        ``health`` words are set only by the end of the failing rank's launch."""
        return bool(torch.cat([self.health[:1], self.flags]).any().item())

    def failures(self) -> list[str]:
        return given_up_waits(self.health, REGIONS)


def unsupported_reason(device, *, w_gate, bias, w13, w13s, w2, w2s, shared=None, post_norm=None) -> str | None:
    """None when the device and one layer's weights are what the kernel fixes, else why not. ``shared``: the shared
    expert's four, row-major. AITER's shuffle flattens some shapes, so ``w13`` .. ``w2s`` are checked by size."""
    p = torch.cuda.get_device_properties(device)
    if not p.gcnArchName.startswith("gfx950") or p.multi_processor_count != BLOCKS:
        return f"{p.gcnArchName} with {p.multi_processor_count} compute units (needs gfx950 with {BLOCKS})"
    want = {"w_gate": (w_gate, (E, H), torch.bfloat16), "bias": (bias, (E,), torch.float32),
            "w13": (w13, E * 2 * RI * H, None), "w13s": (w13s, E * 2 * RI * (H // 32), None),
            "w2": (w2, E * H * RI, None), "w2s": (w2s, E * H * (RI // 32), None)}  # fmt: skip
    if shared is not None:
        shapes = ((2 * RI, H), (2 * RI, H // 32), (H, RI), (H, RI // 32))
        if len(shared) != len(shapes):
            return f"shared: {len(shared)} tensors (needs {len(shapes)})"
        want.update({f"shared[{i}]": (t, n, None) for i, (t, n) in enumerate(zip(shared, shapes))})
    if post_norm is not None:
        want["post_norm"] = (post_norm, (H,), torch.bfloat16)
    for name, (t, size, dtype) in want.items():
        if t is None or (t.numel() if isinstance(size, int) else tuple(t.shape)) != size or not t.is_contiguous() or \
                (t.dtype != dtype if dtype else t.element_size() != 1) or t.device != w_gate.device:
            got = None if t is None else f"{tuple(t.shape)} {t.dtype} on {t.device}"
            return f"{name}: {got} (needs {size} contiguous {dtype or '1-byte'} elements on {w_gate.device})"
    return None


def _launch(state, key: Build, w: FfnWeights, x, residual, slot, out, tl):
    s = x.shape[0]
    for t in (x, out) if residual is None else (x, residual, out):
        assert t.shape == (s, H) and t.dtype == torch.bfloat16 and t.is_contiguous()
    assert 1 <= s <= MAX_S and 0 <= slot < K.SLOTS and key.rows == s and key.timeline == (tl is not None)
    assert key.tp in (1, state.tp) and (key.tp == 1 or w.post_norm.nbytes == 2 * H)
    ptr = [0 if t is None else t.data_ptr() for t in (
        x, residual, w.post_norm, w.w_gate, w.bias, w.w13, w.w13s, w.w2, w.w2s, *(w.shared or (None,) * 4), out,
        state.scratch, state.peer_table, state.epoch)]  # fmt: skip
    _run_compiled(build(key), *ptr, slot, state.rank, state.health.data_ptr(), state.alarm,
                  0 if tl is None else tl.data_ptr(), torch.cuda.current_stream())  # fmt: skip
    return out


def ffn_routed(state: FfnState, x, w_gate, bias, w13, w13s, w2, w2s, *, slot: int, shared=None, route_scale=2.5,
               out=None, tl=None, key: Build | None = None):  # fmt: skip
    """This rank's partial MoE output, bf16 [S, 6144], of the normalized rows ``x`` bf16 [S, 6144], S <= ``MAX_S``: the
    routed experts, plus the shared expert when ``shared`` is given. ``slot``: the launch's place in the forward
    (0 .. 255, once a forward); the caller runs ``state.step_begin()`` before the forward's first launch."""
    out = torch.empty_like(x) if out is None else out
    if key is None:
        key = Build(rows=x.shape[0], route_scale=route_scale, shared=shared is not None, timeline=tl is not None)
    return _launch(state, key, FfnWeights(w_gate, bias, w13, w13s, w2, w2s, shared), x, None, slot, out, tl)


def ffn(state: FfnState, w: FfnWeights, attn_partial, residual, *, slot: int, out=None, route_scale=2.5, eps=1e-5,
        tl=None, key: Build | None = None):  # fmt: skip
    """The settled stream after the layer's FFN half, bf16 [S, 6144], equal on every rank: h = residual + the ranks'
    summed ``attn_partial``; h + the ranks' summed MoE output of post_norm(h). ``out`` is neither input."""
    out = torch.empty_like(residual) if out is None else out
    assert state.tp > 1 and w.shared is not None and out.data_ptr() not in (attn_partial.data_ptr(), residual.data_ptr())
    if key is None:
        key = Build(rows=residual.shape[0], route_scale=route_scale, shared=True, tp=state.tp, eps=eps,
                    timeline=tl is not None)  # fmt: skip
    return _launch(state, key, w, attn_partial, residual, slot, out, tl)


def _mode(state, w, attn_partial, residual, *, slot, out=None, route_scale=2.5, eps=1e-5):
    return (state.tp, route_scale, eps)


def _sizes(mode):
    return tuple(range(1, MAX_S + 1))


def _inputs(mode, n, state, w, attn_partial, residual, *, slot, out=None, route_scale=2.5, eps=1e-5):
    rows = lambda: torch.zeros((n, H), dtype=torch.bfloat16, device=residual.device)  # noqa: E731
    return (state, w, rows(), rows()), {"slot": slot, "route_scale": route_scale, "eps": eps}


@warm_up.entry("moe.ffn_mxfp8_h6144_i256_e256_top8", mode=_mode, sizes=_sizes, inputs=_inputs)
def ffn_launch(state, w, attn_partial, residual, *, slot, out=None, route_scale=2.5, eps=1e-5):
    """``ffn`` whose first call compiles every row count. The ranks then meet once, so that no launch waits on a rank
    that still compiles."""
    from flydsl.utils import env

    mode = (route_scale, eps)
    if mode not in state.compiled and not env.compile.compile_only:
        torch.distributed.barrier(group=state.group)
        state.compiled.add(mode)
    return ffn(state, w, attn_partial, residual, slot=slot, out=out, route_scale=route_scale, eps=eps)
