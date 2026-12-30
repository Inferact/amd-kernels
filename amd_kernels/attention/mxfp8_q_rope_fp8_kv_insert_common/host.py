# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Query projection (MXFP8 codes -> heads x dim) with the query RoPE + e4m3 quant in its epilogue, and the KV RoPE +
e4m3 cache insert: routes a call by (heads, head dim, rotary dim, K) to the shape package (``_ROUTES``); ``_ROWS``
holds the row counts at which it beat the served chain (the bf16 GEMM, then ``rope_fp8_kv_insert``)."""

from amd_kernels.routes import Prepared, Routes, Rows, check, first

_ROUTES = Routes(
    "mxfp8_q_rope_fp8_kv_insert",
    {(64, 512, 64, 1280): "amd_kernels.attention.mxfp8_q_rope_fp8_kv_insert_h64_d512_rot64_k1280"},
    ("heads", "dim", "rotary_dim", "k"),
)
# beat the served chain in graph replay, cold weights (benchmark_chain.py, to 16384 rows); 32768: the package's MAX_ROWS
_ROWS = Rows((80, 256), (288, 32768))


def mxfp8_q_rope_fp8_kv_insert_shapes() -> frozenset:
    """(heads, head dim, rotary dim, K) keys."""
    return _ROUTES.shapes()


def _key(codes, q_fp8, cos_sin_cache):
    if codes.dim() != 2 or q_fp8.dim() != 3 or cos_sin_cache.dim() != 2:
        return None
    return (q_fp8.shape[1], q_fp8.shape[2], cos_sin_cache.shape[1], codes.shape[1])


def _unsupported(codes, scale, weight, weight_scale, q_fp8, kv_cache, cos_sin_cache, kv=None, slot_mapping=None,
                 positions=None) -> str | None:  # fmt: skip
    key = _key(codes, q_fp8, cos_sin_cache)
    if key is None:
        return ("mxfp8_q_rope_fp8_kv_insert: codes must be [rows, K], q_fp8 [rows, heads, dim], cos_sin_cache "
                "[positions, rot]")
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    pkg = _ROUTES.package(key)
    if not pkg.supports_mxfp8_q_rope_fp8_kv_insert(codes, scale, weight, weight_scale, kv_cache, cos_sin_cache, kv=kv,
                                                   q_fp8=q_fp8, slot_mapping=slot_mapping, positions=positions):
        return "mxfp8_q_rope_fp8_kv_insert: the kernel does not take these inputs (dtype, layout, rows or device)"
    m = codes.shape[0]
    if tuple(scale.shape) != ((m + 31) // 32 * 32, codes.shape[1] // 32):
        return "mxfp8_q_rope_fp8_kv_insert: scale must be the shuffled E8M0 layout [ceil(rows / 32) * 32, K / 32]"
    return None


def mxfp8_q_rope_fp8_kv_insert_blocker(codes, scale, weight, weight_scale, kv, q_fp8, kv_cache, slot_mapping, positions,
                                       cos_sin_cache, kv_scale=None, q_scale_inv=None,
                                       n_insert=None) -> str | None:  # fmt: skip
    """None when a package serves the projection + query RoPE / e4m3 and the KV RoPE / e4m3 insert of these tensors
    at this row count."""
    return first(
        _unsupported(codes, scale, weight, weight_scale, q_fp8, kv_cache, cos_sin_cache, kv, slot_mapping, positions),
        _ROWS.blocker("mxfp8_q_rope_fp8_kv_insert", codes.shape[0]),
    )


def mxfp8_q_rope_fp8_kv_insert(codes, scale, weight, weight_scale, kv, q_fp8, kv_cache, slot_mapping, positions,
                               cos_sin_cache, kv_scale, q_scale_inv, n_insert=None):  # fmt: skip
    """``q_fp8`` = e4m3(RoPE(bf16(codes @ W^T)) * q_scale_inv); RoPE(kv) of the rows with a slot into the e4m3 cache;
    as the shape package's ``mxfp8_q_rope_fp8_kv_insert`` (``weight`` / ``weight_scale`` in its layout: use
    ``prepare_mxfp8_q_rope_fp8_kv_insert``)."""
    check(_unsupported(codes, scale, weight, weight_scale, q_fp8, kv_cache, cos_sin_cache, kv, slot_mapping, positions))
    return _ROUTES.package(_key(codes, q_fp8, cos_sin_cache)).mxfp8_q_rope_fp8_kv_insert(
        codes, scale, weight, weight_scale, kv, q_fp8, kv_cache, slot_mapping, positions, cos_sin_cache, kv_scale,
        q_scale_inv, n_insert)  # fmt: skip


class Mxfp8QRopeFp8KvInsert(Prepared):
    """The op bound to one query projection weight (in the GEMM's layout): ``h(codes, scale, kv, q_fp8, kv_cache,
    slot_mapping, positions, cos_sin_cache, kv_scale, q_scale_inv)``."""

    op = "mxfp8_q_rope_fp8_kv_insert"

    def __init__(self, weight, weight_scale):
        self.weight, self.weight_scale = weight, weight_scale

    def blocker(self, codes, scale, kv, q_fp8, kv_cache, slot_mapping, positions, cos_sin_cache, kv_scale=None,
                q_scale_inv=None, n_insert=None) -> str | None:  # fmt: skip
        return mxfp8_q_rope_fp8_kv_insert_blocker(codes, scale, self.weight, self.weight_scale, kv, q_fp8, kv_cache,
                                                  slot_mapping, positions, cos_sin_cache)  # fmt: skip

    def __call__(self, codes, scale, kv, q_fp8, kv_cache, slot_mapping, positions, cos_sin_cache, kv_scale,
                 q_scale_inv, n_insert=None):  # fmt: skip
        return mxfp8_q_rope_fp8_kv_insert(codes, scale, self.weight, self.weight_scale, kv, q_fp8, kv_cache,
                                          slot_mapping, positions, cos_sin_cache, kv_scale, q_scale_inv,
                                          n_insert)  # fmt: skip


def prepare_mxfp8_q_rope_fp8_kv_insert(weight, weight_scale, *, heads: int, rotary_dim: int,
                                       weight_preshuffled=None) -> Mxfp8QRopeFp8KvInsert | str:  # fmt: skip
    """The bound projection, or the reason no shape package serves it.

    Args:
        weight: e4m3 [heads * dim, K], the checkpoint's row-major layout.
        weight_scale: E8M0 scales per 1 x 32 ([N, K / 32]) or 32 x 32 ([N / 32, K / 32]) block.
        weight_preshuffled: the same weight already in AITER's (16, 16) preshuffle (used as is, no copy).
    """
    import torch

    if weight.dim() != 2 or weight.dtype != torch.float8_e4m3fn or weight.shape[0] % heads:
        return f"mxfp8_q_rope_fp8_kv_insert: weight {tuple(weight.shape)} {weight.dtype} is not e4m3 [heads * dim, K]"
    key = (heads, weight.shape[0] // heads, rotary_dim, weight.shape[1])
    reason = _ROUTES.blocker(key)
    if reason is not None:
        return reason
    from amd_kernels.gemm.mxfp8_common.prepared import preshuffled

    w, s = preshuffled(weight, weight_scale, weight_preshuffled)
    return Mxfp8QRopeFp8KvInsert(w, s)
