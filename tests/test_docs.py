"""Docs-drift guard: every variable in .env.example must be documented in llms-full.txt."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "llms-full.txt").exists(), reason="docs not present (sdist)")


def test_env_vars_documented() -> None:
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    full = (ROOT / "llms-full.txt").read_text(encoding="utf-8")
    names = re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", env, flags=re.MULTILINE)
    missing = [n for n in names if n not in full and not n.endswith(("_HOME", "_CONFIG", "_LOG_LEVEL"))]
    assert not missing, f"undocumented in llms-full.txt: {missing}"
