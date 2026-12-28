# Copyright (c) 2026, QuACK team.
"""Pull-mode AG+GEMM vs NCCL all-gather + cuBLAS vs the plain GEMM (quack/distributed/all_gather_pull.py).

    torchrun --nproc_per_node=4 benchmarks/benchmark_ag_pull_gemm.py --shape 160:6288:7168 \
        --tile 128x224x1x1 --swizzle 4 --num-k-blocks 14 --window 2

One call per CUDA graph; before every replay this rank's rows are written (the producer) and the epoch
advanced, then an L2 flush (everything cold), a device spin and a device-side cross-rank barrier
(symmetric memory); replays 1 s apart, rotating order; CUPTI span of each graph launch's kernels; mean
of the per-replay max over ranks.
"""

import argparse
import json
import os
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

from quack.distributed import AllGatherPull
from quack.gemm import gemm as quack_gemm


def _spans(trace_path):
    with open(trace_path) as f:
        ev = json.load(f)["traceEvents"]
    launches = sorted((e["ts"], e["args"]["correlation"]) for e in ev
                      if e.get("cat") == "cuda_runtime" and e.get("name", "").startswith("cudaGraphLaunch"))
    sp = {}
    for e in ev:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            c = e.get("args", {}).get("correlation")
            t0, t1 = float(e["ts"]), float(e["ts"]) + float(e["dur"])
            sp[c] = [min(sp[c][0], t0), max(sp[c][1], t1)] if c in sp else [t0, t1]
    return [tuple(sp[c]) for _, c in launches]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="160:6288:7168", help="rows per rank : N : K")
    ap.add_argument("--tile", default="128x224x1x1")
    ap.add_argument("--swizzle", type=int, default=8)
    ap.add_argument("--num-k-blocks", type=int, default=14)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--replays", type=int, default=5)
    ap.add_argument("--gap", type=float, default=1.0)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    tm, tn, cm, cn = (int(v) for v in args.tile.split("x"))
    shard_m, n, k = (int(v) for v in args.shape.split(":"))
    m = shard_m * world
    torch.manual_seed(1234)
    w = (torch.randn(n, k, device=device) / k**0.5).to(torch.bfloat16)
    torch.manual_seed(1000 + rank)
    x = torch.randn(shard_m, k, device=device).to(torch.bfloat16)
    a_ref = torch.empty(m, k, dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(a_ref, x)
    pg = AllGatherPull(m, k, torch.bfloat16, num_k_blocks=args.num_k_blocks, window=args.window)
    d = {name: torch.empty(m, n, dtype=torch.bfloat16, device=device) for name in ("pull", "plain", "nccl")}
    a_nccl = torch.empty(m, k, dtype=torch.bfloat16, device=device)
    gemm_kw = dict(is_dynamic_persistent=False, max_swizzle_size=args.swizzle)

    def pull():
        quack_gemm(pg.a, w, d["pull"], None, None, tm, tn, cm, cn, ag_args=pg.args(advance=False), **gemm_kw)

    def plain():
        quack_gemm(a_ref, w, d["plain"], None, None, tm, tn, cm, cn, **gemm_kw)

    def nccl_cublas():
        dist.all_gather_into_tensor(a_nccl, x)
        torch.matmul(a_nccl, w.t(), out=d["nccl"])

    ops = {"pull": pull, "plain": plain, "nccl+cublas": nccl_cublas}
    pg.a_local().copy_(x)
    pg.advance()
    for fn in ops.values():
        fn()
    torch.cuda.synchronize()
    ok = torch.equal(pg.a, a_ref) and torch.equal(d["pull"], d["plain"])
    graphs = {}
    for name, fn in ops.items():
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        graphs[name] = g
        torch.cuda.synchronize()
    flush = torch.empty(3 * torch.cuda.get_device_properties(device).L2_cache_size // 4, device=device)
    names, order = list(ops), []
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for r in range(args.replays):
            for j in range(len(names)):
                name = names[(r + j) % len(names)]
                pg.a_local().copy_(x)
                if name == "pull":
                    pg.advance()
                flush.sum()
                torch.cuda._sleep(600_000)
                pg.ready_handle.barrier()
                graphs[name].replay()
                torch.cuda.synchronize()
                order.append(name)
                time.sleep(args.gap)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(path)
        spans = _spans(path)
    mine = {name: [] for name in names}
    for name, (t0, t1) in zip(order, spans):
        mine[name].append(t1 - t0)
    allt, allok = [None] * world, [None] * world
    dist.all_gather_object(allt, mine)
    dist.all_gather_object(allok, ok)
    if rank == 0:
        print(f"# world {world} M={m} N={n} K={k} tile {args.tile} swizzle {args.swizzle} "
              f"K blocks {args.num_k_blocks} slices {pg.slices} window {args.window}; bitwise {all(allok)}")
        for name in names:
            per = [max(allt[q][name][i] for q in range(world)) for i in range(args.replays)]
            print(f"{name:>12s}: mean {statistics.fmean(per):8.2f} us  min {min(per):8.2f}  max {max(per):8.2f}")
    # all collectives are done; tearing the group down after NCCL work captured in graphs hangs
    os._exit(0)


if __name__ == "__main__":
    main()
