"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from commodities_quant.config import Settings, load_settings
from commodities_quant.instruments import load_instruments
from commodities_quant.storage import save_history

#: Contracts of the synthetic stored histories written by the ``seeded`` fixture.
SEEDED_CONTRACTS = {
    "ZS": ("ZSX26", "ZSF27", "ZSH27"),
    "ZC": ("ZCZ26", "ZCH27", "ZCK27"),
    "ZM": ("ZMZ26", "ZMF27", "ZMH27"),
    "ZL": ("ZLZ26", "ZLF27", "ZLH27"),
}


@pytest.fixture(autouse=True)
def _no_package_env(monkeypatch):
    """Tests never see the developer's COMMODITIES_QUANT_* variables.

    With COMMODITIES_QUANT_DEVICE set, an invalid-config test became a valid live ``fetch`` that wrote into ./data.
    """
    for name in ("COMMODITIES_QUANT_DEVICE", "COMMODITIES_QUANT_CONFIG", "COMMODITIES_QUANT_HOME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_forced_colour(monkeypatch):
    """Tests see plain output even where colour is forced (GitHub Actions, Jupyter, a developer's FORCE_COLOR).

    Rich reads these variables when a console is made; Typer reads them once, at import, into ``FORCE_TERMINAL``, and
    its coloured help split ``--version`` with escape codes on CI.
    """
    for name in ("FORCE_COLOR", "PY_COLORS", "GITHUB_ACTIONS"):
        monkeypatch.delenv(name, raising=False)
    try:
        from typer import rich_utils
    except ImportError:
        return
    monkeypatch.setattr(rich_utils, "FORCE_TERMINAL", None)


@pytest.fixture(scope="session")
def instruments():
    """The built-in instrument specs.

    Returns:
        Mapping root -> ContractSpec.
    """
    return load_instruments()


def write_histories(data: Path, roots=tuple(SEEDED_CONTRACTS), seed: int = 4) -> None:
    """Synthetic stored histories (weekdays 2026-08-03..2026-12-08) for ``roots`` under ``data/curves``."""
    specs = load_instruments()
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-08-03", "2026-12-08")
    for root in roots:
        level = 1000 * np.cumprod(1 + rng.normal(0.001, 0.01, len(days)))
        rows = [(d, c, float(level[i]) + k) for i, d in enumerate(days) for k, c in enumerate(SEEDED_CONTRACTS[root])]
        frame = pd.DataFrame(
            {
                "base_date": [d for d, _, _ in rows],
                "contract": [c for _, c, _ in rows],
                "maturity": [pd.Timestamp(specs[root].maturity(c)) for _, c, _ in rows],
                "last_price": [p for _, _, p in rows],
            }
        ).astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})
        assert save_history(frame, data / "curves" / f"{root.lower()}_curve_history.parquet")


@pytest.fixture
def seeded(tmp_path: Path) -> Settings:
    """Settings on a temporary data dir holding synthetic ZS, ZC, ZM and ZL histories."""
    path = tmp_path / "config.toml"
    path.write_text('data_dir = "data"\n', encoding="utf-8")
    write_histories(tmp_path / "data")
    return load_settings(path)
