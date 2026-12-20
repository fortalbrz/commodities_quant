"""Live smoke tests against Yahoo Finance; deselected by default (``pytest -m live``)."""

from __future__ import annotations

import datetime as dt

import pytest

from commodities_quant.curves import CurveService
from commodities_quant.providers.yahoo import YahooProvider

pytestmark = pytest.mark.live


def test_live_zs_history(instruments):
    today = dt.date.today()
    zs = instruments["ZS"]
    history = YahooProvider(n=4).curve_history(zs, today - dt.timedelta(days=30), today)
    assert not history.empty
    assert set(history["contract"].str[:2]) == {"ZS"}


@pytest.mark.parametrize("root", ["ZS", "ZC", "ZW", "ZM", "ZL", "KC", "SB", "CL", "NG", "GC", "RB", "HO"])
def test_live_latest_curve_per_instrument(instruments, root):
    if root not in instruments:
        pytest.skip(f"{root} not in the starter set")
    result = CurveService(YahooProvider(), instruments[root]).latest_curve(dt.date.today(), n=3)
    assert result.ok, result.error
