"""Release packaging: single-source version, changelog, sdist contents, CI and release workflows."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from commodities_quant import __version__

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
pytestmark = pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a source checkout (sdist)")


def _project() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_version_single_source() -> None:
    meta = _project()
    assert meta["project"]["dynamic"] == ["version"]
    assert "version" not in meta["project"]
    assert meta["tool"]["hatch"]["version"]["path"] == "src/commodities_quant/__init__.py"
    assert __version__ == "1.2.0"


def test_changelog_has_version() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{__version__}]" in text


def test_metadata() -> None:
    project = _project()["project"]
    assert set(project["urls"]) == {"Homepage", "Documentation", "Issues", "Changelog"}
    assert {"options", "implied-volatility", "value-at-risk", "fastapi"} <= set(project["keywords"])
    assert not {"ipykernel", "nbclient", "nbformat", "plotly"} & {d.split(">")[0] for d in project["dependencies"]}
    assert "commodities-quant[cli,stats,api]" in project["optional-dependencies"]["all"]


def test_python_floor_is_3_12() -> None:
    project = _project()["project"]
    assert project["requires-python"] == ">=3.12"
    versions = [
        c.rsplit(" ", 1)[1] for c in project["classifiers"] if c.startswith("Programming Language :: Python :: 3")
    ]
    assert versions == ["3.12", "3.13"]
    assert not [d for d in project["dependencies"] if d.startswith("tomli")]  # tomllib is in the standard library
    ruff = tomllib.loads((ROOT / "ruff.toml").read_text(encoding="utf-8"))
    assert ruff["target-version"] == "py312"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"


def test_plain_sync_installs_what_the_tests_import() -> None:
    # tests/test_gallery_notebook.py runs the notebook's cells, so CI (`uv sync` without --group) needs plotly too.
    assert _project()["tool"]["uv"]["default-groups"] == ["dev", "notebooks"]


def test_sdist_excludes() -> None:
    sdist = _project()["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert sdist["only-include"] == ["src", "tests", "README.md", "LICENSE", "CHANGELOG.md", "pyproject.toml"]


def test_workflows() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pull_request:" in ci
    assert "branches: [main]" in ci
    assert "tags" not in ci
    assert "--extra cli --extra stats --extra api" in ci
    assert 'python: ["3.12", "3.13"]' in ci
    assert all(v in ci for v in ("ubuntu-latest", "windows-latest"))
    assert 'uv pip install --resolution lowest-direct -e ".[cli,stats,api]"' in ci  # the minimums in pyproject.toml
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'tags: ["v*"]' in release
    assert "pypa/gh-action-pypi-publish" in release
    assert "id-token: write" in release
    assert "secrets." not in release  # trusted publishing: no token


def test_third_party_actions_pinned_to_commits() -> None:
    import re

    for name in ("ci.yml", "release.yml"):
        text = (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        for action in re.findall(r"uses:\s*(\S+)", text):
            if not action.startswith("actions/"):
                assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action), f"{name}: {action} is not pinned"
