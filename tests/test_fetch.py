"""Tests for the priority fetch over a product's providers."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pandas as pd
import pytest

from commodities_quant import ConfigError
from commodities_quant.config import load_settings
from commodities_quant.fetch import FetchResult, fetch_history
from commodities_quant.models import HISTORY_COLUMNS

D = dt.date
START, END = D(2026, 12, 7), D(2026, 12, 8)


def _rows(*rows: tuple[str, str, float]) -> pd.DataFrame:
    df = pd.DataFrame(
        [(pd.Timestamp(d), c, pd.Timestamp("2027-01-14"), p) for d, c, p in rows],
        columns=list(HISTORY_COLUMNS),
    )
    return df.astype({"base_date": "datetime64[ns]", "maturity": "datetime64[ns]", "last_price": "float64"})


class Fake:
    def __init__(self, frame=None, error: Exception | None = None, failed=(), **options):
        self.frame = frame
        self.error = error
        self.failed_dates = list(failed)
        self.options = options
        self.calls: list[tuple] = []

    def curve_history(self, spec, start, end):
        self.calls.append((spec.root, start, end))
        if self.error is not None:
            raise self.error
        return self.frame


def _settings(*providers: str, options=None):
    settings = load_settings()
    zs = dataclasses.replace(settings.spec("ZS"), providers=providers)
    return dataclasses.replace(settings, provider_options=options or {}), zs


def test_earlier_provider_wins_conflicts():
    settings, zs = _settings("a", "b")
    a = Fake(_rows(("2026-12-08", "ZSF27", 1.0)))
    b = Fake(_rows(("2026-12-08", "ZSF27", 2.0)))
    result = fetch_history(zs, START, END, settings, factories={"a": lambda: a, "b": lambda: b})
    assert isinstance(result, FetchResult)
    assert list(result.history["last_price"]) == [1.0]
    assert a.calls == b.calls == [("ZS", START, END)]


def test_later_provider_fills_gaps():
    settings, zs = _settings("a", "b")
    a = Fake(_rows(("2026-12-08", "ZSF27", 1.0)))
    b = Fake(_rows(("2026-12-07", "ZSF27", 2.0), ("2026-12-08", "ZSF27", 3.0)))
    result = fetch_history(zs, START, END, settings, factories={"a": lambda: a, "b": lambda: b})
    assert list(result.history["last_price"]) == [2.0, 1.0]
    assert result.errors == ()


def test_failing_provider_does_not_stop_others(caplog):  # Review Focus 4
    settings, zs = _settings("a", "b")
    a = Fake(error=RuntimeError("vendor down"))
    b = Fake(_rows(("2026-12-08", "ZSF27", 3.0)))
    with caplog.at_level("ERROR"):
        result = fetch_history(zs, START, END, settings, factories={"a": lambda: a, "b": lambda: b})
    assert list(result.history["last_price"]) == [3.0]
    assert len(result.errors) == 1
    assert "a" in result.errors[0]
    assert "vendor down" in result.errors[0]
    assert "vendor down" in caplog.text


def test_empty_and_none_frames_are_skipped():
    settings, zs = _settings("a", "b")
    result = fetch_history(zs, START, END, settings, factories={"a": lambda: Fake(None), "b": lambda: Fake(_rows())})
    assert result.history.empty
    assert tuple(result.history.columns) == HISTORY_COLUMNS


def test_failed_dates_are_collected():
    settings, zs = _settings("a", "b")
    a = Fake(_rows(), failed=[D(2026, 12, 8)])
    b = Fake(_rows(), failed=[D(2026, 12, 7), D(2026, 12, 8)])
    result = fetch_history(zs, START, END, settings, factories={"a": lambda: a, "b": lambda: b})
    assert result.failed_dates == (D(2026, 12, 7), D(2026, 12, 8))


def test_options_reach_the_factory():
    settings, zs = _settings("a", options={"a": {"timeout": 9}})
    made: list[Fake] = []

    def factory(**options):
        made.append(Fake(_rows(), **options))
        return made[-1]

    fetch_history(zs, START, END, settings, factories={"a": factory})
    assert made[0].options == {"timeout": 9}


def test_unknown_provider_raises_before_fetching():
    settings, zs = _settings("a", "nope")
    a = Fake(_rows())
    with pytest.raises(ConfigError, match="nope"):
        fetch_history(zs, START, END, settings, factories={"a": lambda: a})
    assert a.calls == []


def test_spec_without_providers_raises():
    settings, zs = _settings()
    with pytest.raises(ConfigError, match="no providers"):
        fetch_history(zs, START, END, settings, factories={})


def test_malformed_frame_does_not_abort_the_fetch(instruments):  # final review, Focus 4 class
    settings = load_settings(None)
    spec = dataclasses.replace(instruments["ZS"], providers=("bad", "good"))
    bad = Fake(pd.DataFrame({"date": [1], "px": [2.0]}))
    good = Fake(_rows(("2026-12-07", "ZSF27", 1.0)))
    result = fetch_history(spec, START, END, settings, {"bad": lambda **_: bad, "good": lambda **_: good})
    assert list(result.history["last_price"]) == [1.0]
    assert len(result.errors) == 1
    assert result.errors[0].startswith("bad:")


def test_rows_of_other_roots_are_dropped(instruments, caplog):
    settings = load_settings(None)
    spec = dataclasses.replace(instruments["ZS"], providers=("mixed",))
    mixed = Fake(_rows(("2026-12-07", "ZSF27", 1.0), ("2026-12-07", "ZCH27", 4.0)))
    result = fetch_history(spec, START, END, settings, {"mixed": lambda **_: mixed})
    assert list(result.history["contract"]) == ["ZSF27"]
    assert "other roots" in caplog.text
