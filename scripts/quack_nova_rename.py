# Copyright (c) 2026, QuACK team.
"""Rewrite a copy of the quack package (or loose .py files) to the import name quack_nova.

    python scripts/quack_nova_rename.py DIR [--version VERSION]

Rewrites, in place under DIR: imports of quack, torch.ops.quack, the "quack::" custom-op
namespace, quack.<module> references (also in strings and comments) and module == "quack"
comparisons; with --version, sets DIR/__init__.py's __version__. Exits 1 if any reference
to the top-level name quack is left in code (docstrings and comments are not code).
"""

import argparse
import ast
import re
import sys
from pathlib import Path

NEW = "quack_nova"
_RULES = (
    # from quack import x / from quack.y import x / import quack.y as z / import quack as q
    (re.compile(r"^(\s*)(from|import)(\s+)quack(?=[\s.,]|$)", re.M), rf"\1\2\3{NEW}"),
    (re.compile(r"\btorch\.ops\.quack\b"), f"torch.ops.{NEW}"),
    # quack::op (torch.library / cute_op names), quack.module (module paths, messages)
    (re.compile(r"""(?<![\w./-])quack(?=::|\.[A-Za-z_"'])"""), NEW),
    (re.compile(r"""(==\s*)(["'])quack\2"""), rf"\1\2{NEW}\2"),
)
# Kept on purpose: autotuner.PACKAGE_NAME names the QUACK_* env vars and ~/.quack; its
# cache keys carry __version__, which differs.
_KEEP = {("autotuner.py", "quack")}
_LEFT = re.compile(r"(?<![\w./-])quack(::|\.|$)")


def rewrite_source(text: str) -> tuple[str, int]:
    count = 0
    for pattern, repl in _RULES:
        text, n = pattern.subn(repl, text)
        count += n
    return text, count


def _docstring_ids(tree: ast.AST) -> set:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            ids.add(id(node.value))
    return ids


def leftovers(path: Path, text: str) -> list:
    """Code references to the top-level name quack: imports, names, strings, torch.ops."""
    tree = ast.parse(text, filename=str(path))
    skip = _docstring_ids(tree)
    found = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            if node.module == "quack" or (node.module or "").startswith("quack."):
                found.append((line, f"from {node.module} import"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "quack" or alias.name.startswith("quack."):
                    found.append((line, f"import {alias.name}"))
        elif isinstance(node, ast.Name) and node.id == "quack":
            found.append((line, "name quack"))
        elif isinstance(node, ast.Attribute) and node.attr == "quack":
            found.append((line, "attribute .quack"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in skip or (path.name, node.value) in _KEEP:
                continue
            if node.value == "quack" or _LEFT.search(node.value):
                found.append((line, f"string {node.value[:60]!r}"))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--version")
    args = parser.parse_args()
    changed = rewrites = 0
    left = []
    for path in sorted(args.dir.rglob("*.py")):
        text = path.read_text()
        new, n = rewrite_source(text)
        if path == args.dir / "__init__.py" and args.version:
            new, k = re.subn(
                r'^__version__ = ".*"$', f'__version__ = "{args.version}"', new, flags=re.M
            )
            assert k == 1, "no __version__ line"
        if new != text:
            path.write_text(new)
            changed += 1
            rewrites += n
        left += [(path, line, what) for line, what in leftovers(path, new)]
    print(f"quack_nova_rename: {rewrites} rewrites in {changed} files under {args.dir}")
    for path, line, what in left:
        print(f"LEFT {path}:{line}: {what}")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
