# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The contract of the GLM-5.4 sparse MLA decode kernel (torch only).

Inputs. ``q [T, 64, 576]`` e4m3 with one per-tensor fp32 ``q_scale``; two paged e4m3
caches ``[blocks, block, 576]`` (or flat ``[rows, 576]``) with one per-tensor fp32
``kv_scale``: a row is 512 latent dims followed by 64 RoPE dims, the latent is K_nope and
also V, the RoPE tail only enters the dot; per query row t the ragged slot lists
``main_indices[main_indptr[t]:main_indptr[t + 1]]`` and ``extra_indices[...]`` (slot s is
row ``(s // block) * block_stride + s % block`` of its cache; the list is the causality,
window and top-k membership, both lists form one key set); optional per-head fp32
``sink`` (``exp(sink)`` joins the softmax denominator as a key without a value).

``attention_reference``: ``S = q k^T * q_scale * kv_scale * scale`` over the listed keys
and the sink in fp64 from the exact e4m3 values, ``O = P V_latent * kv_scale``, rounded to
bf16 (RNE). A row with no key gives 0.

Tolerances (``check_close``): cosine of the kernel's bf16 output to the reference per
query row >= ``COS_MIN`` (0.999, single e4m3 P; ``p_terms=2`` reaches >= 0.9999); two
runs of the kernel are bit for bit equal.
"""

import torch

NUM_HEADS = 64
LATENT = 512
ROPE = 64
ROW = LATENT + ROPE
FP8_MAX = 448.0
COS_MIN = 0.999


def _rows(cache: torch.Tensor, indices: torch.Tensor, block_stride: int | None) -> torch.Tensor:
    idx = indices.long()
    if cache.dim() == 2:
        return cache.view(torch.float8_e4m3fn)[idx]
    block = cache.shape[1]
    stride = block if block_stride is None else block_stride
    row = (idx // block) * stride + idx % block
    flat = cache.view(torch.float8_e4m3fn).as_strided((cache.shape[0] * stride, ROW), (ROW, 1))
    return flat[row]


def attention_reference(
    q, q_scale, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices,
    kv_scale, sink, scale, main_block_stride=None, extra_block_stride=None,
) -> torch.Tensor:  # fmt: skip
    """fp64 attention of every row, bf16 ``[T, 64, 512]``."""
    t_rows = q.shape[0]
    out = torch.zeros((t_rows, NUM_HEADS, LATENT), dtype=torch.float64, device=q.device)
    qf = q.view(torch.float8_e4m3fn).double() * float(q_scale)
    mp = main_indptr.tolist()
    xp = None if extra_indptr is None else extra_indptr.tolist()
    sinkd = None if sink is None else sink.double()
    for t in range(t_rows):
        parts = [_rows(main_cache, main_indices[mp[t] : mp[t + 1]], main_block_stride)]
        if extra_cache is not None:
            parts.append(_rows(extra_cache, extra_indices[xp[t] : xp[t + 1]], extra_block_stride))
        kv = torch.cat(parts).double() * float(kv_scale)
        if kv.shape[0] == 0:
            continue
        s = torch.einsum("hd,kd->hk", qf[t], kv) * scale
        if sinkd is not None:
            s = torch.cat([s, sinkd[:, None]], dim=1)
            p = torch.softmax(s, dim=1)[:, :-1]
        else:
            p = torch.softmax(s, dim=1)
        out[t] = p @ kv[:, :LATENT]
    return out.bfloat16()


def check_close(out: torch.Tensor, ref: torch.Tensor, name: str) -> float:
    """Cosine of the kernel's bf16 rows to the reference, per row (``COS_MIN``)."""
    empty = (ref.flatten(1) == 0).all(dim=1)
    assert not torch.isnan(out.float()).any(), name
    assert (out[empty] == 0).all(), name
    cos = torch.nn.functional.cosine_similarity(out[~empty].double().flatten(1), ref[~empty].double().flatten(1), dim=1)
    got = cos.min().item() if cos.numel() else 1.0
    assert got >= COS_MIN, (name, got)
    return got
