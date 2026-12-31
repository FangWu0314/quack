#!/usr/bin/env bash
# Build quack_nova: this tree's quack/ under the import name quack_nova (distribution
# quack-kernels-nova), installable next to quack-kernels. See README.md, "quack_nova".
#   bash scripts/build_quack_nova.sh OUT_DIR
# Env: QUACK_NOVA_COMMIT (short commit, required when the tree is not a git checkout),
#      PYTHON (default python3; needs pip, setuptools, wheel; no network access needed).
# Output: OUT_DIR/dist/*.whl, OUT_DIR/quack_nova-<version>/ (pip --target overlay with
# dist-info), OUT_DIR/tests/ (fork tests rewritten to quack_nova), OUT_DIR/BUILD_INFO.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: build_quack_nova.sh OUT_DIR}
py=${PYTHON:-python3}
# Dependency versions this fork was last validated with; widen only after the
# revalidation procedure in README.md passes.
CUTLASS_DSL_VERSION=4.6.2
TVM_FFI_VERSION=0.1.11
# The quack/dsl modules that patch CuTe DSL process-wide, and dsl/__init__.py that installs
# them; their sha256 goes into quack_nova/_build_info.py (an installed quack must match).
DSL_PATCH_FILES=(__init__.py cute_tensor_indexing.py cute_tensor.py mixed_constexpr_if.py
  cute_dsl_ptxas.py)

upstream=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$root/quack/__init__.py")
[[ -n "$upstream" ]] || { echo "no __version__ in quack/__init__.py" >&2; exit 2; }
commit=${QUACK_NOVA_COMMIT:-}
if [[ -z "$commit" ]] && git -C "$root" rev-parse HEAD >/dev/null 2>&1; then
  commit=$(git -C "$root" rev-parse --short=7 HEAD)
  [[ -z "$(git -C "$root" status --porcelain -- quack)" ]] || commit="$commit.dirty"
fi
[[ -n "$commit" ]] || { echo "not a git checkout: set QUACK_NOVA_COMMIT" >&2; exit 2; }
version="$upstream+nova.$commit"
[[ ! -e "$out/src" ]] || { echo "$out/src exists; use a new OUT_DIR" >&2; exit 2; }
mkdir -p "$out/src" "$out/dist" "$out/tests"
out=$(cd "$out" && pwd)

tar -C "$root" --exclude=__pycache__ -cf - quack | tar -C "$out/src" -xf -
mv "$out/src/quack" "$out/src/quack_nova"
cp "$root/LICENSE" "$out/src/"
"$py" "$root/scripts/quack_nova_rename.py" "$out/src/quack_nova" --version "$version"
"$py" - "$root/quack/dsl" "$out/src/quack_nova/_build_info.py" "$version" \
  "${DSL_PATCH_FILES[@]}" <<'PY'
import hashlib
import sys
from pathlib import Path

dsl, out, version, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4:]
digests = {name: hashlib.sha256((dsl / name).read_bytes()).hexdigest() for name in names}
out.write_text(
    '"""Written by scripts/build_quack_nova.sh."""\n\n'
    f'VERSION = "{version}"\n'
    "# sha256 of the quack/dsl sources (before the rename) that patch CuTe DSL process-wide.\n"
    f"DSL_PATCH_SOURCES = {digests!r}\n"
)
PY
cat > "$out/src/pyproject.toml" <<TOML
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"

[project]
name = "quack-kernels-nova"
version = "$version"
description = "QuACK $upstream with the pull all-gather GEMM, under the import name quack_nova"
requires-python = ">=3.10"
dependencies = [
    "nvidia-cutlass-dsl==$CUTLASS_DSL_VERSION",
    "apache-tvm-ffi==$TVM_FFI_VERSION",
    "torch",
    "torch-c-dlpack-ext",
    "einops",
]

[project.optional-dependencies]
cu13 = ["nvidia-cutlass-dsl[cu13]==$CUTLASS_DSL_VERSION"]

[tool.setuptools.packages.find]
where = ["."]
include = ["quack_nova*"]
TOML
"$py" -m pip wheel -q --no-deps --no-build-isolation --no-index -w "$out/dist" "$out/src"
whl=$(ls "$out"/dist/quack_kernels_nova-*.whl)
overlay="$out/quack_nova-$version"
"$py" -m pip install -q --no-deps --no-compile --no-index --target "$overlay" "$whl"
cp "$root/tests/test_ag_pull_gemm.py" "$out/tests/"
"$py" "$root/scripts/quack_nova_rename.py" "$out/tests"
"$py" "$root/scripts/check_quack_nova_isolation.py" "$overlay"
{
  echo "version $version"
  echo "wheel $(basename "$whl") sha256 $(sha256sum "$whl" | cut -d' ' -f1)"
  echo "overlay $overlay ($(find "$overlay" -type f | wc -l) files)"
  echo "declared nvidia-cutlass-dsl==$CUTLASS_DSL_VERSION apache-tvm-ffi==$TVM_FFI_VERSION"
} | tee "$out/BUILD_INFO"
