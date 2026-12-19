# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""One row count per eight-rank process set, us per call, MAX over ranks, median of alternated rounds.

``PYTHONPATH=. python3 benchmarks/norm/allreduce_ergo_residual_rmsnorm_h8192_ranks8/benchmark_allreduce.py``

Decode rows (CUDA graphs over input sets larger than the LLC): AITER's custom all-reduce of the branch partial (and of
the shared expert's), then vLLM's Triton ``ergo_residual_norm`` (``stock``), against the fused call. ``--shared`` times
the post-FFN call (two inputs), else the post-attention call. ``--prefill`` (eager, events): vLLM's all-reduce of each
partial (AITER's custom all-reduce below 64 MiB, else RCCL ``all_reduce``) + the Triton boundary against the fused
call. ``--rows-per-wg`` adds the kernel at fixed rows per
workgroup, ``--variants`` adds both shared-expert variants.
"""
import argparse
import contextlib
import json
import statistics

import torch
import torch.distributed as dist

H = 8192
EPS = 1e-12
_NCCL = None


def fused(comm, x, res, pw, bc, rc, nw, s, ss, rout, nxt, combined=None, per=None):
    """The kernel with its variant and grid forced (``None``: the host's choice)."""
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import host
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import kernel as K
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.ipc import _f32_bits, _run_compiled

    m = x.shape[0]
    comb = host.combined(m, s is not None) if combined is None else combined
    g = K.grid_for(m) if per is None else -(-m // per)
    assert g <= K.MAX_SLOTS, f"{m} rows at {per} a workgroup need {g} workgroups, the mailboxes hold {K.MAX_SLOTS}"
    _run_compiled(K.compile_allreduce_ergo_residual_rmsnorm(s is not None, comm.world, comb), m, g, comm.rank,
                  x.data_ptr(), s.data_ptr() if s is not None else 0, comm.buf_table.data_ptr(),
                  comm.counts.data_ptr(), res.data_ptr(), rout.data_ptr(), pw.data_ptr(), bc.data_ptr(),
                  rc.data_ptr(), nw.data_ptr(), ss.data_ptr() if s is not None else 0, nxt.data_ptr(),
                  _f32_bits(EPS), torch.cuda.current_stream())


def worker(rank, errors, m, shared, rounds, prefill, pers, variants):
    from amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8 import ErgoBoundaryComm
    from vllm.models.ergo.nvidia.ops.norm import residual_norm

    global _NCCL
    torch.manual_seed(7000 + rank)
    dev = torch.device("cuda", rank)
    comm = ErgoBoundaryComm(rank, dist.group.WORLD, dev)
    set_bytes = m * H * (2 * (2 if shared else 1) + 4)
    n = 2 if prefill else max(8, min(100, int(600e6 // set_bytes)))
    bf = lambda *s: torch.randn(*s, device=dev, dtype=torch.bfloat16)  # noqa: E731
    f32 = lambda *s: torch.randn(*s, device=dev, dtype=torch.float32)  # noqa: E731
    xs = [bf(m, H) * 0.5 for _ in range(n)]
    ss = [bf(m, H) * 0.5 for _ in range(n)] if shared else [None] * n
    res = [f32(m, H) for _ in range(n)]
    pw, bc, rc, nw = 1 + 0.1 * f32(H), 0.5 + 0.1 * f32(H), 1 + 0.1 * f32(H), 1 + 0.1 * f32(H)
    sscale = 0.3 + 0.1 * f32(H) if shared else None
    routs = [torch.empty(m, H, device=dev) for _ in range(2)]
    nxts = [torch.empty(m, H, device=dev, dtype=torch.bfloat16) for _ in range(2)]
    fns, ca = {}, None
    if prefill and m * H * 2 >= 64 * 1024 * 1024:
        if _NCCL is None:
            _NCCL = dist.new_group(backend="nccl")

        def stock(i):  # in place: the timing does not depend on the values
            dist.all_reduce(xs[i], group=_NCCL)
            if shared:
                dist.all_reduce(ss[i], group=_NCCL)
            return residual_norm(xs[i], res[i], pw, bc, rc, nw, EPS, shared=ss[i], shared_scale=sscale)

        fns["stock"] = (None, stock)
    else:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

        ca = CustomAllreduce(group=dist.group.WORLD, device=dev, max_size=64 * 1024 * 1024)

        def stock(i):
            b = ca.custom_all_reduce(xs[i])
            s = ca.custom_all_reduce(ss[i]) if shared else None
            return residual_norm(b, res[i], pw, bc, rc, nw, EPS, shared=s, shared_scale=sscale)

        fns["stock"] = (None if prefill else ca, stock)

    def add(name, **kw):
        fns[name] = (None, lambda i: fused(comm, xs[i], res[i], pw, bc, rc, nw, ss[i], sscale, routs[i % 2],
                                           nxts[i % 2], **kw))

    add("fused")
    if variants and shared:
        add("two_slices", combined=False)
        add("combined", combined=True)
    for per in pers:
        add(f"rows_per_wg_{per}", per=per)
    for _, fn in fns.values():
        fn(0)
    torch.cuda.synchronize()
    run = {}
    if prefill:
        run = {k: (lambda fn=fn: fn(0)) for k, (_, fn) in fns.items()}
        calls = 1
    else:
        for k, (cm, fn) in fns.items():
            g = torch.cuda.CUDAGraph()
            with (cm.capture() if cm else contextlib.nullcontext()), torch.cuda.graph(g):
                for i in range(n):
                    fn(i)
            g.replay()
            run[k] = g.replay
        calls = n
    torch.cuda.synchronize()
    reps = 3 if prefill or n >= 20 else 10
    keys = list(run)
    ts = {k: [] for k in keys}
    for r in range(rounds):
        for k in keys if r % 2 == 0 else keys[::-1]:
            dist.barrier()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(True), torch.cuda.Event(True)
            a.record()
            for _ in range(reps):
                run[k]()
            b.record()
            b.synchronize()
            ts[k].append(a.elapsed_time(b) * 1e3 / (reps * calls))
    every = [None] * dist.get_world_size()
    dist.all_gather_object(every, ts)
    if rank == 0:
        out = dict(rows=m, shared=shared, sets=n)
        for k in keys:
            out[k] = round(statistics.median([max(v[k][r] for v in every) for r in range(rounds)]), 2)
        out["speedup"] = round(out["stock"] / out["fused"], 3)
        print(json.dumps(out), flush=True)
    comm.close()
    if ca is not None:
        ca.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", type=int, default=[1, 7, 14, 28, 56, 72, 112, 144, 224, 288])
    p.add_argument("--shared", action="store_true")
    p.add_argument("--prefill", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--rows-per-wg", nargs="*", type=int, default=[])
    p.add_argument("--variants", action="store_true")
    p.add_argument("--ranks", type=int, default=8, choices=(4, 8))
    a = p.parse_args()
    from tests.multi_gpu import run_on_gpus

    for m in a.rows:
        run_on_gpus(worker, m, a.shared, a.rounds, a.prefill, a.rows_per_wg, a.variants, world=a.ranks)
