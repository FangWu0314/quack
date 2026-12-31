# Copyright (c) 2026, QuACK team.
"""Multi-rank correctness tests for the in-kernel pull all-gather (quack/distributed/all_gather_pull.py).

Runs under torchrun (one rank per GPU); the pytest entry point spawns torchrun on the available GPUs.

    torchrun --nproc_per_node=4 tests/test_ag_pull_gemm.py
    pytest tests/test_ag_pull_gemm.py -x
"""

import os
import subprocess
import sys

import pytest
import torch

NUM_ITERS = 4  # exercises epoch monotonicity of the ready word and the per-K-block counters


def _run_rank():
    import torch.distributed as dist

    from quack.distributed import AllGatherPull
    from quack.gemm import gemm as quack_gemm

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda", rank % torch.cuda.device_count())
    dist.init_process_group("nccl", device_id=device)
    failures = []
    # (shard_m, n, k, (tile_M, tile_N, cluster_M, cluster_N), num_k_blocks, window, late rank or None)
    cases = [
        (160, 6288, 7168, (128, 224, 1, 1), 14, 2, None),
        (80, 12440, 7168, (128, 256, 1, 1), 14, 2, None),
        (256, 4096, 7168, (256, 256, 2, 1), 14, 1, None),  # 2-CTA MMA
        (160, 6288, 7168, (128, 224, 1, 1), 14, 2, 1),  # rank 1 starts late: the ready wait must hold
        (2048, 2048, 7168, (256, 256, 2, 1), 56, 1, None),  # large M, narrow K blocks
        (40, 6288, 7168, (128, 192, 2, 1), 14, 2, None),  # pieces of 16, 16 and 8 rows per rank
        (5, 6288, 7168, (128, 192, 2, 1), 14, 4, 1),  # one partial piece per rank, rank 1 late
    ]
    for shard_m, n, k, (tm, tn, cm, cn), nblk, window, late in cases:
        torch.manual_seed(1234)  # same B on all ranks
        b = (torch.randn(n, k, device=device) / k**0.5).to(torch.bfloat16)
        pg = AllGatherPull(shard_m * world, k, torch.bfloat16, num_k_blocks=nblk, window=window)
        d = torch.empty(shard_m * world, n, dtype=torch.bfloat16, device=device)
        d_ref = torch.empty_like(d)
        a_ref = torch.empty(shard_m * world, k, dtype=torch.bfloat16, device=device)
        for it in range(NUM_ITERS):
            torch.manual_seed(1000 * it + rank)  # per-rank, per-iteration rows
            x = torch.randn(shard_m, k, device=device).to(torch.bfloat16)
            dist.all_gather_into_tensor(a_ref, x)
            torch.cuda.synchronize()
            dist.barrier()
            if late == rank:
                torch.cuda._sleep(50_000_000)  # tens of ms before this rank writes its rows and starts
            pg.a_local().copy_(x)
            quack_gemm(pg.a, b, d, None, None, tm, tn, cm, cn, is_dynamic_persistent=False, ag_args=pg.args())
            quack_gemm(a_ref, b, d_ref, None, None, tm, tn, cm, cn, is_dynamic_persistent=False)
            torch.cuda.synchronize()
            label = f"shard_m={shard_m} n={n} tile={tm}x{tn}x{cm}x{cn} blocks={nblk} late={late} it={it}"
            if not torch.equal(pg.a, a_ref):
                failures.append(f"rank{rank} {label}: gathered A differs")
            if not torch.equal(d, d_ref):
                err = (d.float() - d_ref.float()).abs().max().item()
                failures.append(f"rank{rank} {label}: D differs from the plain GEMM (max abs {err})")
            dist.barrier()
    gathered = [None] * world
    dist.all_gather_object(gathered, failures)
    if rank == 0:
        flat = [f for fs in gathered for f in fs]
        print("\n".join(flat) if flat else "all pull-mode cases bitwise equal", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if any(gathered):
        sys.exit(1)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs >= 2 GPUs")
def test_ag_pull_gemm():
    nproc = min(4, torch.cuda.device_count())
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", __file__]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]


if __name__ == "__main__":
    _run_rank()
