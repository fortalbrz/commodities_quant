"""sdk_quick_start.md: every code block runs, in order, on the shipped seed data; every image and link exists."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "sdk_quick_start.md"
pytestmark = pytest.mark.skipif(
    not DOC.exists() or not (ROOT / "data" / "curves").is_dir(), reason="docs or seed data not present (sdist)"
)


def _blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", DOC.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_code_blocks_run_in_order(monkeypatch, capsys) -> None:
    pytest.importorskip("arch")
    pytest.importorskip("statsmodels")
    monkeypatch.chdir(ROOT)
    namespace: dict = {"__name__": "sdk_quick_start"}
    blocks = _blocks()
    assert len(blocks) >= 14
    for i, code in enumerate(blocks, 1):
        try:
            exec(compile(code, f"sdk_quick_start.md block {i}", "exec"), namespace)  # ruff: ignore[exec]
        except Exception as exc:  # re-raised with the block, so a failure names the sample
            raise AssertionError(f"block {i} failed: {type(exc).__name__}: {exc}\n{code}") from exc
    out = capsys.readouterr().out
    assert "1.7011" in out  # Haug's Black-76 example


def test_images_and_local_links_exist() -> None:
    text = DOC.read_text(encoding="utf-8")
    targets = re.findall(r"!?\[[^\]]*\]\(([^)#\s]+)", text)
    local = [t for t in targets if not t.startswith(("http", "mailto"))]
    assert any(t.endswith(".png") for t in local)
    missing = [t for t in local if not (ROOT / t).exists()]
    assert not missing, missing


def test_readme_links_quick_start_and_every_notebook() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(sdk_quick_start.md)" in readme
    missing = [
        nb.name
        for nb in sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
        if f"notebooks/{nb.name}" not in readme
    ]
    assert not missing, missing
    assert "llms-full.txt" in DOC.read_text(encoding="utf-8")
