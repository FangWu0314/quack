# Copyright (c) 2026, QuACK team.
"""In-kernel pull all-gather for AG+GEMM (AllGatherArguments.pull_*, GemmSm100 only).

The GEMM kernel gathers A itself: every rank writes its own rows into its slot of a symmetric A buffer
(the producer kernel does this before the GEMM), and one extra warpgroup per CTA pulls the peers' rows
K block by K block while the MMA runs; the A load warp waits per K block. Design notes and measurements:
docs/ag_pull.md.

    pg = AllGatherPull(m_total, k, torch.bfloat16)
    pg.a_local().copy_(x)                    # or have the producer write there directly
    gemm(pg.a, w, d, None, None, tile_M, tile_N, cluster_M, cluster_N, ag_args=pg.args())
"""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from quack.gemm import AllGatherArguments

PIECE_BYTES = 16384  # one piece = rows x K-block bytes; the sender preloads 8 x 16 B per thread (128 threads)


class AllGatherPull:
    """Symmetric buffers and per-call arguments of the pull mode.

    Contract: a rank may overwrite a_local() only after every rank's previous GEMM on this buffer has
    finished reading it (in a model, a collective between layers gives this); there is no double buffer.
    """

    def __init__(
        self,
        m_total: int,
        k: int,
        dtype: torch.dtype,
        group: dist.ProcessGroup | None = None,
        device: torch.device | None = None,
        num_k_blocks: int = 14,
        window: int = 2,
    ):
        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world = dist.get_world_size(self.group)
        self.device = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        assert m_total % self.world == 0
        self.shard_m = m_total // self.world
        self.num_k_blocks = num_k_blocks
        self.window = window
        # rows per piece: as many as fit PIECE_BYTES; a rank's last piece may be shorter
        block_row_bytes = k * dtype.itemsize // num_k_blocks
        self.piece_rows = min(self.shard_m, max(1, PIECE_BYTES // block_row_bytes))
        self.slices = -(-self.shard_m // self.piece_rows)
        self.a = symm_mem.empty((m_total, k), dtype=dtype, device=self.device)
        self.a_handle = symm_mem.rendezvous(self.a, self.group.group_name)
        self.ready = symm_mem.empty(1, dtype=torch.int32, device=self.device)
        self.ready_handle = symm_mem.rendezvous(self.ready, self.group.group_name)
        assert self.ready_handle.multicast_ptr, "AG pull mode needs NVLink multicast (NVLS)"
        self.ready.zero_()
        self.counters = torch.zeros(num_k_blocks, dtype=torch.int64, device=self.device)
        self.epoch = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.peer_bases = torch.tensor(self.a_handle.buffer_ptrs, dtype=torch.int64, device=self.device)
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def a_local(self) -> torch.Tensor:
        """This rank's rows of the gathered A: the producer writes them here before the GEMM."""
        return self.a[self.rank * self.shard_m : (self.rank + 1) * self.shard_m]

    def advance(self):
        """Advance the epoch by one call, on the current stream (once per GEMM call, before it)."""
        self.epoch.add_(1)

    def args(self, advance: bool = True) -> AllGatherArguments:
        """Arguments of the next GEMM call; by default advances the epoch first (graph-capturable)."""
        if advance:
            self.advance()
        return AllGatherArguments(
            flags=self.ready,
            epoch=self.epoch,
            num_shards=1,
            first_shard=0,
            num_chunks=1,
            pull_peer_bases=self.peer_bases.data_ptr(),
            pull_ready_mc=self.ready_handle.multicast_ptr,
            pull_counters=self.counters.data_ptr(),
            pull_rank=self.rank,
            pull_world=self.world,
            pull_num_k_blocks=self.num_k_blocks,
            pull_slices=self.slices,
            pull_piece_rows=self.piece_rows,
            pull_window=self.window,
        )
