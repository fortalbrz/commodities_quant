"""Every module imports cleanly as the first import of a fresh interpreter (no circular imports)."""

from __future__ import annotations

import subprocess
import sys

SCRIPT = """
import importlib, pkgutil, sys
import commodities_quant
names = sorted(m.name for m in pkgutil.walk_packages(commodities_quant.__path__, "commodities_quant."))
failed = []
for name in names:
    for loaded in [k for k in sys.modules if k == "commodities_quant" or k.startswith("commodities_quant.")]:
        del sys.modules[loaded]
    try:
        importlib.import_module(name)
    except ImportError as exc:
        failed.append(f"{name}: {exc}")
print(len(names))
print("\\n".join(failed))
"""


def test_each_module_imports_first() -> None:
    cmd = [sys.executable, "-c", SCRIPT]  # fixed script, current interpreter
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout  # ruff: ignore[subprocess-without-shell-equals-true]
    count, *failed = out.strip().splitlines()
    assert int(count) >= 15
    assert failed == []
