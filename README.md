# 🦆 QuACK: A Quirky Assortment of CuTe Kernels 🦆

Kernels are written in the [CuTe-DSL](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html).

## Installation

``` bash
# For CUDA 12.9:
pip install quack-kernels

# For CUDA 13.x:
pip install 'quack-kernels[cu13]' --extra-index-url https://download.pytorch.org/whl/cu130

# Do not use uv for CUDA 13.x installs yet: it can race/install
# nvidia-cutlass-dsl[cu13] in the wrong order (NVIDIA/cutlass#3259):
# https://github.com/NVIDIA/cutlass/issues/3259

# Optional: install NVIDIA matmul heuristics for better untuned GEMM configs
pip install 'quack-kernels[heuristics]'

# Optional: JAX bindings (pulls in jax and jax-tvm-ffi)
pip install 'quack-kernels[jax]'
```

## Requirements

- H100, B200/B300, or RTX 50 GPU
- CUDA toolkit 12.9+
- Python 3.12

## quack_nova (this fork)

This fork adds the in-kernel pull all-gather GEMM that SGLang's K3 KDA entry uses
(`python/sglang/srt/layers/k3_kda_ag_inproj.py`). SGLang also pins upstream `quack-kernels`
(import name `quack`) for its FlashAttention-4 CuTe kernels, so the fork ships as a separate
package: distribution `quack-kernels-nova`, import name `quack_nova`, version
`<upstream>+nova.<commit>`. The source stays upstream-shaped; the rename happens at build time.

``` bash
# Pure Python, no network; outside a git checkout set QUACK_NOVA_COMMIT=<short sha>.
bash scripts/build_quack_nova.sh /tmp/qn
pip install --no-deps /tmp/qn/dist/quack_kernels_nova-*.whl
# or put the overlay first on PYTHONPATH: /tmp/qn/quack_nova-<version>
```

The script copies `quack/` to `quack_nova/`; rewrites the absolute `quack` imports,
`torch.ops.quack`, the `quack::` op namespace and module-path strings (so the JIT cache
fingerprint hashes quack_nova's own sources); builds the wheel and a `pip install --target`
overlay that keeps the dist-info; writes `tests/test_ag_pull_gemm.py` rewritten to
`OUT_DIR/tests/`; and runs `scripts/check_quack_nova_isolation.py`.

Tested with (declared exactly in the wheel): nvidia-cutlass-dsl 4.6.2, apache-tvm-ffi 0.1.11;
torch 2.13.0+cu130 (not pinned), next to quack-kernels 0.6.4, on 8 x B300 (SM103).

The rename cannot separate what a process holds once: nvidia-cutlass-dsl, apache-tvm-ffi,
torch, and the CuTe DSL patches of `quack/dsl` (process-wide; the package imported first
installs them). Hence the exact pins; the sha256 of the patch sources (`quack/dsl/` files
`__init__.py`, `cute_tensor_indexing.py`, `cute_tensor.py`, `mixed_constexpr_if.py`,
`cute_dsl_ptxas.py`) stored in `quack_nova/_build_info.py`, which an installed
quack-kernels must match (checked by the isolation check and at SGLang startup, so a
quack-kernels bump that leaves these files alone keeps quack_nova usable); and SGLang's
startup checks (versions, import, pull fields, a bitwise self-check per kernel
configuration and kind; a failure raises on every rank).

Revalidation, for a serving image with another cutlass-dsl, tvm-ffi, torch or quack-kernels:

1. Build and install quack_nova in that image.
2. `python scripts/check_quack_nova_isolation.py`.
3. `torchrun --nproc_per_node=8 OUT_DIR/tests/test_ag_pull_gemm.py`.
4. SGLang: `test/registered/unit/layers/test_k3_kda_ag_inproj.py` (CPU) and
   `python test/registered/kernels/ops/kimi_k3/test_kda_ag_inproj_entry.py` (8 x SM100 /
   SM103, bitwise against AttnRes + NCCL all-gather).
5. Pass: widen the versions in `scripts/build_quack_nova.sh`, SGLang's `_VALIDATED_VERSIONS`
   and its `python/pyproject.toml` pins together, and rebuild (new wheel version). Fail:
   rebase this branch onto the upstream QuACK release that matches the new cutlass-dsl, and
   repeat.

## Kernels 🐥

- 🦆 RMSNorm forward + backward
- 🦆 Softmax forward + backward
- 🦆 Cross entropy forward + backward
- 🦆 Layernorm forward + backward
- 🦆 Hopper gemm + epilogue
- 🦆 Blackwell gemm + epilogue
- 🦆 Blackwell GeForce gemm + epilogue

## Usage

```
from quack import rmsnorm, softmax, cross_entropy
```

JAX bindings are also available for some kernels (see [docs/jax.md](docs/jax.md)):

```
from quack.softmax_jax import softmax
```

## Documentations

- [JAX interface](docs/jax.md) — optional `jax` + `jax-tvm-ffi` bindings, see `quack/softmax_jax.py` for an example.

[2025-07-10] We have a comprehensive
[blogpost](media/2025-07-10-membound-sol.md) on how to get memory-bound kernels
to speed-of-light, right in the comfort of Python thanks to the [CuTe-DSL](https://docs.nvidia.com/cutlass/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html).

## Performance

<div align="center">
<figure>
  <img
  src="media/bf16_kernel_benchmarks_single_row.svg"
  >
</figure>
</div>

See our [blogpost](media/2025-07-10-membound-sol.md) for the details.

## Development

To set up the development environment:

```bash
pip install -e '.[dev]'
pre-commit install

# For CUDA 13.x:
pip install 'quack-kernels[dev,cu13]' --extra-index-url https://download.pytorch.org/whl/cu130

# Do not use uv for CUDA 13.x installs yet; use pip instead.
# See https://github.com/NVIDIA/cutlass/issues/3259
```
