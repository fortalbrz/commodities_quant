"""Unit-root tests (``unitroot``, ``stats`` extra)."""

from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
from commodities_quant import unitroot
from commodities_quant.errors import DependencyError


def _series(seed: int, phi: float, n: int = 600) -> pd.Series:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    out = np.zeros(n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + e[t]
    return pd.Series(out, index=pd.bdate_range("2020-01-01", periods=n))


def test_unit_root_random_walk() -> None:
    table = unitroot.unit_root(_series(0, 1.0))
    assert list(table.index) == ["adf", "dfgls", "pp", "kpss", "za"]
    assert list(table.columns) == ["stat", "pvalue", "lags", "nobs", "crit_1", "crit_5", "crit_10", "null", "reject_5"]
    assert table.loc["kpss", "null"] == "stationary"
    assert (table.drop("kpss")["null"] == "unit root").all()
    assert unitroot.verdict(table) == "unit root"


def test_unit_root_stationary() -> None:
    table = unitroot.unit_root(_series(1, 0.5))
    assert unitroot.verdict(table) == "stationary"
    assert bool(table.loc["adf", "reject_5"])
    assert not bool(table.loc["kpss", "reject_5"])


def test_unit_root_maic_and_subset() -> None:
    table = unitroot.unit_root(_series(2, 0.5), tests=("adf", "kpss"), trend="ct")
    assert list(table.index) == ["adf", "kpss"]
    from arch.unitroot import ADF

    assert table.loc["adf", "lags"] == ADF(_series(2, 0.5), trend="ct", method="maic").lags


def test_verdict_inconclusive() -> None:
    table = pd.DataFrame({"reject_5": [False, False, False]}, index=["adf", "dfgls", "kpss"])
    assert unitroot.verdict(table) == "inconclusive"


def test_unknown_test_is_config_error() -> None:
    from commodities_quant.errors import ConfigError

    with pytest.raises(ConfigError, match="nope"):
        unitroot.unit_root(_series(3, 0.5), tests=("nope",))


def test_short_inputs_give_nan(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        table = unitroot.unit_root(_series(4, 0.5, n=8))
    assert table["stat"].isna().all()
    assert unitroot.verdict(table) == "inconclusive"
    assert "unit root" in caplog.text
    const = unitroot.unit_root(pd.Series(np.ones(100)))
    assert const["stat"].isna().all()


def test_missing_arch_raises_dependency_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "arch.unitroot", None)
    with pytest.raises(DependencyError, match=r"commodities-quant\[stats\]"):
        unitroot.unit_root(_series(5, 0.5))
