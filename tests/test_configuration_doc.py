"""configuration.md lists every table, key and default, and its examples load."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from commodities_quant import config, instruments, spreads
from commodities_quant.config import load_settings
from commodities_quant.parameters import builtin_parameters

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "configuration.md").read_text(encoding="utf-8")
EXAMPLES = re.findall(r"```toml\n(.*?)```", GUIDE, re.DOTALL)


def _shown(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    return f'"{value}"' if isinstance(value, str) else str(value)


def _section(title: str) -> str:
    return GUIDE.split(f"\n## {title}", 1)[1].split("\n## ", 1)[0]


def test_every_parameter_is_described_with_its_default() -> None:
    parts = re.split(r"\*\*`\[parameters\.(\w+)\]`\*\*", _section("9."))
    described = dict(zip(parts[1::2], parts[2::2], strict=True))
    assert set(described) == set(builtin_parameters())
    for name, keys in builtin_parameters().items():
        rows = re.findall(r"^\| `(\w+)` \| `(.*?)` \| .* \| (.+) \|$", described[name], re.MULTILINE)
        assert {k: v for k, v, _ in rows} == {k: _shown(v) for k, v in keys.items()}, name


def test_every_other_key_is_described() -> None:
    assert all(f"`{key}`" in GUIDE or f"`[{key}]`" in GUIDE for key in config._KEYS)
    for key in (*instruments._REQUIRED, *instruments._OPTIONAL):
        assert f"| `{key}` |" in _section("6."), key
    for key in (*spreads._KEYS, *spreads._LEG_KEYS):
        assert f"| `{key}` |" in _section("7."), key


@pytest.mark.parametrize("text", EXAMPLES, ids=[e.splitlines()[0][:40] for e in EXAMPLES])
def test_the_examples_load(text, tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    assert load_settings(path).source == path.resolve()


def test_links_point_to_headings() -> None:
    headings = {
        re.sub(r"[^\w\- ]", "", line.lstrip("#").strip().lower()).replace(" ", "-")
        for line in GUIDE.splitlines()
        if line.startswith("#")
    }
    assert set(re.findall(r"\]\(#([^)]+)\)", GUIDE)) <= headings
    assert "configuration.md" in (ROOT / "README.md").read_text(encoding="utf-8")
