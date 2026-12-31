# Copyright (c) 2026, QuACK team.
"""Isolation check of a quack_nova build; each step runs in a fresh interpreter.

    python scripts/check_quack_nova_isolation.py [OVERLAY_DIR]

1. `import quack_nova.gemm` (and the JIT cache fingerprint) loads no quack / quack.* module.
2. If quack (quack-kernels) is importable too: both import in one process, in either order,
   with separate torch op namespaces, and its quack/dsl patch sources (process-wide CuTe DSL
   patches; the first import wins) match the sha256 stored in quack_nova._build_info.
OVERLAY_DIR (a `pip install --target` of the wheel) is put first on PYTHONPATH.
"""

import os
import subprocess
import sys
from pathlib import Path

_ISOLATED = """
import sys
import quack_nova, quack_nova.gemm, quack_nova.cute_dsl_utils
from quack_nova.cache import jit
fingerprint = jit._compute_source_fingerprint()
leaked = sorted(m for m in sys.modules if m == "quack" or m.startswith("quack."))
assert not leaked, f"quack modules loaded: {leaked[:8]}"
print("isolated", quack_nova.__version__, quack_nova.__file__, fingerprint[:16])
"""
_DSL = """
import hashlib, importlib.util, os
from quack_nova._build_info import DSL_PATCH_SOURCES
root = os.path.join(importlib.util.find_spec("quack").submodule_search_locations[0], "dsl")
def digest(name):
    path = os.path.join(root, name)
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.isfile(path) else ""
differ = [name for name, d in sorted(DSL_PATCH_SOURCES.items()) if digest(name) != d]
assert not differ, f"CuTe DSL patch sources of {root} differ: {differ}"
print("dsl patch sources match", root, sorted(DSL_PATCH_SOURCES))
"""
_TOGETHER = """
import sys, torch
first, second = sys.argv[1:3]
for name in (first, second):
    __import__(name + ".gemm_interface")
    getattr(torch.ops, name).gemm.default
import quack, quack_nova
print("together", first, "then", second, quack.__version__, quack_nova.__version__)
"""


def _run(code: str, env: dict, *args: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code, *args], env=env, capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"FAILED:\n{result.stdout}{result.stderr}")
    return result.stdout.strip()


def main() -> int:
    env = dict(os.environ)
    if len(sys.argv) > 1:
        overlay = str(Path(sys.argv[1]).resolve())
        env["PYTHONPATH"] = os.pathsep.join(p for p in (overlay, env.get("PYTHONPATH")) if p)
    print(_run(_ISOLATED, env))
    has_quack = _run("import importlib.util as u; print(u.find_spec('quack') is not None)", env)
    if has_quack != "True":
        print("quack (quack-kernels) not importable: coexistence not checked")
        return 0
    print(_run(_TOGETHER, env, "quack", "quack_nova"))
    print(_run(_TOGETHER, env, "quack_nova", "quack"))
    print(_run(_DSL, env))
    print("ISOLATION OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
