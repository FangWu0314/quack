# Copyright (c) 2026, QuACK team.
"""A quack_nova build loads no quack module and coexists with quack-kernels.

Needs quack_nova on the path (scripts/build_quack_nova.sh); skipped otherwise.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


def test_quack_nova_isolation():
    if importlib.util.find_spec("quack_nova") is None:
        pytest.skip("quack_nova is not installed (scripts/build_quack_nova.sh)")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_quack_nova_isolation.py"
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ISOLATION OK" in result.stdout
