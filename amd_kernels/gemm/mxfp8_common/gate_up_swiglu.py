# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Gate_up GEMM + clamped SwiGLU + MXFP8 out: routes a call by (N, K) of the gate_up weight to the shape package
(``_ROUTES``)."""

from amd_kernels.routes import Prepared, Routes, check

_ROUTES = Routes("mxfp8_gate_up_swiglu_mxfp8", {(4608, 5120): "amd_kernels.gemm.mxfp8_n4608_k5120"}, ("n", "k"))


def mxfp8_gate_up_swiglu_mxfp8_shapes() -> frozenset:
    """(N, K) of the gate_up weight."""
    return _ROUTES.shapes()


def _rows(m: int, n: int, k: int, prequant: bool = False) -> str | None:
    """None when a package's tuned row for ``m`` rows (bf16 ``x``, or MXFP8 codes with ``prequant``) beat the served
    gate_up GEMM + activation + quant chain."""
    reason = _ROUTES.blocker((n, k))
    if reason is not None:
        return reason
    pkg = _ROUTES.package((n, k))
    table = pkg.kernel.SWIGLU_PREQUANT if prequant else pkg.kernel.SWIGLU
    if not pkg.serves(m, table=table):
        return f"mxfp8_gate_up_swiglu_mxfp8: at {m} rows the served chain is faster"
    return None


def mxfp8_gate_up_swiglu_mxfp8_blocker(x, weight, weight_scale) -> str | None:
    """None when a package serves the gate_up + SwiGLU + MXFP8 of bf16 ``x`` and beats the served chain."""
    return _rows(x.shape[0], *weight.shape)


def mxfp8_gate_up_swiglu_mxfp8_prequant_blocker(codes, scale, weight, weight_scale) -> str | None:
    """The same for row-major MXFP8 codes."""
    return _rows(codes.shape[0], *weight.shape, prequant=True)


def mxfp8_gate_up_swiglu_mxfp8(x, weight, weight_scale):
    """``(codes, scales)`` of ``silu(min(g, 10)) * clamp(u, -10, 10)`` over ``x @ W^T`` (gate | up halves) in MXFP8;
    ``weight`` from ``preshuffle_mxfp8_weight``."""
    check(_ROUTES.blocker(tuple(weight.shape)))
    return _ROUTES.package(tuple(weight.shape)).gate_up_swiglu_mxfp8(x, weight, weight_scale)


def mxfp8_gate_up_swiglu_mxfp8_prequant(codes, scale, weight, weight_scale):
    """The same on row-major MXFP8 codes [M, K] and e8m0 scales [M, K / 32]."""
    check(_ROUTES.blocker(tuple(weight.shape)))
    return _ROUTES.package(tuple(weight.shape)).gate_up_swiglu_mxfp8_prequant(codes, scale, weight, weight_scale)


class Mxfp8GateUpSwiglu(Prepared):
    """gate_up + SwiGLU + MXFP8 bound to one weight: ``h(x)`` on bf16, ``h(codes, scales)`` on MXFP8 codes."""

    op = "mxfp8_gate_up_swiglu_mxfp8"

    def __init__(self, weight, weight_scale):
        self.weight, self.weight_scale = weight, weight_scale

    def blocker(self, x, x_scale=None) -> str | None:
        return _rows(x.shape[0], *self.weight.shape, prequant=x_scale is not None)

    def __call__(self, x, x_scale=None):
        if x_scale is None:
            return mxfp8_gate_up_swiglu_mxfp8(x, self.weight, self.weight_scale)
        return mxfp8_gate_up_swiglu_mxfp8_prequant(x, x_scale, self.weight, self.weight_scale)


def prepare_mxfp8_gate_up_swiglu_mxfp8(weight, weight_scale, *, weight_preshuffled=None,
                                       max_num_tokens: int = 1024) -> Mxfp8GateUpSwiglu | str:  # fmt: skip
    """The bound op, compiled, or the reason no package serves the weight; inputs as ``prepare_mxfp8_linear``."""
    from .prepared import prepare_mxfp8_linear

    reason = _ROUTES.blocker(tuple(weight.shape))
    if reason is not None:
        return reason
    linear = prepare_mxfp8_linear(weight, weight_scale, weight_preshuffled=weight_preshuffled,
                                  max_num_tokens=max_num_tokens)
    if isinstance(linear, str):
        return linear
    return Mxfp8GateUpSwiglu(linear.weight, linear.weight_scale)


PREFILL_MIN_ROWS = 2048  # fewer rows run faster as separate launches: benchmark_gate_up_swiglu_prefill.py
PREFILL_MAX_ROWS = 65536  # the family's row domain (the 4-wave core's 32-bit buffer sizes hold M x K)
PREFILL_VARIANTS = ("full", "exp_rcp", "rcp")
_prefill_warmed: set = set()


def _prefill_blocker(codes, scale, n: int, k: int, device) -> str | None:
    import torch

    if codes.dim() != 2 or codes.dtype != torch.float8_e4m3fn or codes.shape[1] != k or not codes.is_contiguous():
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: codes must be contiguous E4M3 [M, K]"
    if (scale.dim() != 2 or scale.element_size() != 1 or tuple(scale.shape) != (codes.shape[0], k // 32)
            or not scale.is_contiguous()):
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: scales must be contiguous row-major E8M0 [M, K / 32]"
    if codes.device != device or scale.device != device:
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: codes and scales must be on the weight's device"
    if codes.shape[0] < PREFILL_MIN_ROWS:
        return f"mxfp8_gate_up_swiglu_mxfp8_prefill: at {codes.shape[0]} rows the served chain is faster"
    if codes.shape[0] > PREFILL_MAX_ROWS:
        return f"mxfp8_gate_up_swiglu_mxfp8_prefill: {codes.shape[0]} rows (at most {PREFILL_MAX_ROWS})"
    return None


def _shuffled_activation_scale(scale):
    """Row-major E8M0 activation scales [M, K / 32] -> the 4-wave core's shuffled layout (rows padded to 32 with 127):
    ``aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave._shuffled_scale`` (one launch) where it exists, else
    ``gemm._preshuffle_activation_scale``."""
    import torch

    scale = scale.view(torch.uint8)
    try:
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import _shuffled_scale
    except ImportError:
        from .gemm import _preshuffle_activation_scale

        return _preshuffle_activation_scale(scale)
    return _shuffled_scale(scale.contiguous())


class Mxfp8GateUpSwigluPrefill(Prepared):
    """gate_up + clamped SwiGLU + MXFP8 for prefill rows on the persistent 4-wave core with the SwiGLU + MXFP8 epilogue
    (``gemm.mxfp8_gate_up_swiglu_4w``), bound to one plain [gate; up] (16, 16)-preshuffled weight read in place:
    ``h(codes, scales)`` on row-major MXFP8 codes [M, K] and E8M0 scales [M, K / 32] -> (codes [M, N / 2], row-major
    E8M0 scales [M, N / 64])."""

    op = "mxfp8_gate_up_swiglu_mxfp8_prefill"

    def __init__(self, weight, row_scale, limit: float, variant: str):
        self.weight, self.row_scale, self.limit, self.variant = weight, row_scale, float(limit), variant
        self.n, self.k = weight.shape

    def blocker(self, codes, scale) -> str | None:
        return _prefill_blocker(codes, scale, self.n, self.k, self.weight.device)

    def __call__(self, codes, scale):
        from .gemm import mxfp8_gate_up_swiglu_4w

        return mxfp8_gate_up_swiglu_4w(codes, _shuffled_activation_scale(scale), self.weight, self.row_scale,
                                       self.limit, paired=True, variant=self.variant)  # fmt: skip


def _warm_up(handle: Mxfp8GateUpSwigluPrefill) -> None:
    """Compile the handle's kernels once per variant: one call at a row count whose plan (``gemm._fourwave_plan``)
    runs the 256x256 tiles and a remainder round of 128x256 sub-tiles (more than 256 parent tiles, 1-128 left over)."""
    import torch

    key = (handle.n, handle.k, handle.limit, handle.variant, handle.weight.device)
    if key in _prefill_warmed:
        return
    cols = handle.n // 256
    first = PREFILL_MIN_ROWS // 256
    tiles = (t for t in range(first, first + 256) if t * cols > 256 and 0 < t * cols % 256 <= 128)
    rows = 256 * next(tiles, first)
    dev = handle.weight.device
    codes = torch.zeros(rows, handle.k, dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.full((rows, handle.k // 32), 127, dtype=torch.uint8, device=dev)
    handle(codes, scale)
    torch.accelerator.synchronize()
    _prefill_warmed.add(key)


def prepare_mxfp8_gate_up_swiglu_mxfp8_prefill(weight_preshuffled, block_scale, *, limit: float = 10.0,
                                               variant: str = "full") -> Mxfp8GateUpSwigluPrefill | str:  # fmt: skip
    """The bound op, compiled, or the reason it does not serve: ``weight_preshuffled`` the E4M3 [gate; up] weight
    [N, K] in the (16, 16) preshuffle (read in place, no copy), ``block_scale`` its 32x32-block E8M0 scales
    [N / 32, K / 32] (or per-row [N, K / 32]).

    ``variant``, the SiLU arithmetic on the bf16 GEMM output: "full" rounds ``silu(g)`` to bf16 before the up product
    (the epilogue of ``mxfp8_n4608_k5120.reference.gate_up_swiglu_reference``); "exp_rcp" computes
    ``g * rcp(1 + exp(-g))`` (device-library exp, hardware rcp) and rounds the product once, the arithmetic of a HIP
    ``silu_and_mul``; "rcp" uses the hardware exp2 / rcp with the "full" rounding."""
    import torch

    from amd_kernels.routes import available

    from .gemm import swiglu_paired_weight_scale

    if not available():
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: needs gfx950 with FlyDSL"
    if variant not in PREFILL_VARIANTS:
        return f"mxfp8_gate_up_swiglu_mxfp8_prefill: variant {variant!r} not in {PREFILL_VARIANTS}"
    if weight_preshuffled.dim() != 2 or weight_preshuffled.element_size() != 1:
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: the weight must be E4M3 [N, K]"
    n, k = weight_preshuffled.shape
    if n % 256 or k % 256 or tuple(block_scale.shape) not in ((n // 32, k // 32), (n, k // 32)):
        return (f"mxfp8_gate_up_swiglu_mxfp8_prefill: N {n} / K {k} / scales {tuple(block_scale.shape)} not served "
                "(N, K % 256; 32x32-block or per-row scales)")
    if not weight_preshuffled.is_contiguous() or weight_preshuffled.data_ptr() % 16:
        return "mxfp8_gate_up_swiglu_mxfp8_prefill: the weight must be contiguous and 16-byte aligned"
    row_scale = swiglu_paired_weight_scale(block_scale.view(torch.uint8), n)
    handle = Mxfp8GateUpSwigluPrefill(weight_preshuffled.view(torch.float8_e4m3fn), row_scale, limit, variant)
    _warm_up(handle)
    return handle
