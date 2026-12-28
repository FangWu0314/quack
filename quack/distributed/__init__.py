# Copyright (c) 2026, QuACK team.
"""Distributed (multi-GPU overlapped) GEMMs.

Package layout:
- all_gather_gemm.py: AllGatherRunner (ce-push transport, gather() context;
  the module docstring is the full design record) and
  BlockScaledAllGatherRunner (adds a scale-factor lane under the same
  arrival flags, for blockscaled GEMMs)
- all_gather_pull.py: AllGatherPull (buffers and arguments of the in-kernel pull
  mode: the GEMM pulls the peers' rows itself, gated per K block; SM100, decode
  shapes; docs/ag_pull.md)
"""

from quack.distributed.all_gather_gemm import (
    AllGatherRunner,
    BlockScaledAllGatherRunner,
)
from quack.distributed.all_gather_pull import AllGatherPull

__all__ = ["AllGatherRunner", "BlockScaledAllGatherRunner", "AllGatherPull"]
