"""Live smoke tests against the B3 public files; deselected by default (``pytest -m live``)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from commodities_quant.providers.b3 import B3Provider
from commodities_quant.providers.b3_mirror import B3MirrorProvider
from commodities_quant.providers.yahoo import YahooProvider

pytestmark = pytest.mark.live

DAYS = 14


@pytest.mark.parametrize("root", ["SOY", "SJC"])
def test_live_b3_settlements(instruments, root):
    today = dt.date.today()
    history = B3Provider().curve_history(instruments[root], today - dt.timedelta(days=DAYS), today)
    assert not history.empty
    assert history["last_price"].gt(0).all()


def test_live_zs_mirror_matches_yahoo(instruments):
    today = dt.date.today()
    zs = instruments["ZS"]
    derived = B3MirrorProvider().curve_history(zs, today - dt.timedelta(days=DAYS), today)
    assert not derived.empty
    code = str(derived.sort_values("maturity")["contract"].iloc[-1])
    yahoo = YahooProvider().history(code, zs)
    b3 = derived.loc[derived["contract"] == code].set_index("base_date")["last_price"]
    both = pd.concat([b3.rename("b3"), yahoo.rename("yahoo")], axis=1, join="inner")
    assert not both.empty
    assert (both["b3"] - both["yahoo"]).abs().max() < 1.0  # settlements vs closes: within a cent
