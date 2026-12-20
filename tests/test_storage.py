"""Tests for parquet history storage."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from commodities_quant.models import HISTORY_COLUMNS
from commodities_quant.storage import load_frame, load_history, merge_history, save_frame, save_history


def _df(rows):
    df = pd.DataFrame(rows, columns=list(HISTORY_COLUMNS))
    df["base_date"] = pd.to_datetime(df["base_date"]).astype("datetime64[ns]")
    df["maturity"] = pd.to_datetime(df["maturity"]).astype("datetime64[ns]")
    df["last_price"] = df["last_price"].astype("float64")
    return df


OLD = _df([("2026-12-07", "ZSF27", "2027-01-14", 1100.0), ("2026-12-08", "ZSF27", "2027-01-14", 1101.0)])
NEW = _df([("2026-12-08", "ZSF27", "2027-01-14", 1999.0), ("2026-12-08", "ZSH27", "2027-03-12", 1111.0)])


def test_roundtrip_creates_parent_dirs(tmp_path):
    path = tmp_path / "a" / "b" / "hist.parquet"
    assert save_history(OLD, path)
    out = load_history(path)
    pd.testing.assert_frame_equal(out, OLD, check_dtype=False)
    assert out["base_date"].dtype == "datetime64[ns]"
    assert out["last_price"].dtype == "float64"


def test_load_missing_file_returns_empty(tmp_path):
    out = load_history(tmp_path / "nope.parquet")
    assert out.empty
    assert tuple(out.columns) == HISTORY_COLUMNS


def test_load_corrupt_file_returns_empty(tmp_path, caplog):
    path = tmp_path / "bad.parquet"
    path.write_bytes(b"not parquet")
    with caplog.at_level("WARNING"):
        assert load_history(path).empty
    assert "bad.parquet" in caplog.text


def test_save_rejects_wrong_columns(tmp_path, caplog):
    path = tmp_path / "x.parquet"
    with caplog.at_level("WARNING"):
        assert not save_history(OLD.drop(columns=["maturity"]), path)
    assert not path.exists()
    assert "columns" in caplog.text


def test_save_rejects_wrong_dtype(tmp_path):
    bad = OLD.copy()
    bad["last_price"] = bad["last_price"].astype(str)
    assert not save_history(bad, tmp_path / "x.parquet")


def test_load_rejects_schema_mismatch(tmp_path):
    path = tmp_path / "x.parquet"
    OLD.rename(columns={"last_price": "px"}).to_parquet(path)
    assert load_history(path).empty


def test_save_is_atomic_overwrite(tmp_path):
    path = tmp_path / "h.parquet"
    save_history(OLD, path)
    save_history(NEW, path)
    assert len(load_history(path)) == 2
    assert [p.name for p in tmp_path.iterdir()] == ["h.parquet"]


def test_merge_keeps_new_dedups_and_sorts():
    out = merge_history(OLD, NEW)
    assert list(out["contract"]) == ["ZSF27", "ZSF27", "ZSH27"]
    assert list(out["base_date"].dt.strftime("%m-%d")) == ["12-07", "12-08", "12-08"]
    assert list(out["last_price"]) == [1100.0, 1999.0, 1111.0]
    assert list(out.index) == [0, 1, 2]
    assert out["last_price"].dtype == "float64"


@pytest.mark.parametrize("which", ["old", "new", "both"])
def test_merge_with_empty(which):
    empty = _df([])
    a, b = {"old": (empty, NEW), "new": (OLD, empty), "both": (empty, empty)}[which]
    out = merge_history(a, b)
    assert tuple(out.columns) == HISTORY_COLUMNS
    assert len(out) == len(a) + len(b)


def test_merge_history_prefer_old_keeps_existing_rows():
    out = merge_history(OLD, NEW, prefer="old")
    row = out.loc[(out["base_date"] == "2026-12-08") & (out["contract"] == "ZSF27")]
    assert row["last_price"].iloc[0] == pytest.approx(1101.0)
    assert "ZSH27" in set(out["contract"])
    assert len(out) == 3


def test_save_refuses_to_overwrite_corrupt_history(tmp_path, caplog):
    # Regression: load_history returns EMPTY for a corrupt file, so merge(load(path), new) + save used to replace the
    # whole accumulated history with only the new rows.
    path = tmp_path / "h.parquet"
    path.write_bytes(b"truncated parquet")
    with caplog.at_level("WARNING"):
        assert not save_history(merge_history(load_history(path), NEW), path)
    assert "refusing to overwrite" in caplog.text
    assert path.read_bytes() == b"truncated parquet"
    assert save_history(NEW, path, force=True)
    assert len(load_history(path)) == 2


def test_save_refuses_to_overwrite_invalid_schema_history(tmp_path):
    path = tmp_path / "h.parquet"
    OLD.rename(columns={"last_price": "px"}).to_parquet(path)
    assert not save_history(NEW, path)
    assert "px" in pd.read_parquet(path).columns


def test_save_frame_any_schema_roundtrip(tmp_path):
    df = pd.DataFrame({"position": ["SB01", "SB02"], "price": [1.0, 2.0]})
    path = tmp_path / "deep" / "f.parquet"
    assert save_frame(df, path)
    pd.testing.assert_frame_equal(load_frame(path, columns=("position", "price")), df, check_dtype=False)
    assert [p.name for p in path.parent.iterdir()] == ["f.parquet"]


def test_save_frame_write_failure_is_sentinel(tmp_path, monkeypatch, caplog):
    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    path = tmp_path / "f.parquet"
    with caplog.at_level("WARNING"):
        assert not save_frame(OLD, path)
    assert "disk full" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_load_frame_missing_corrupt_or_wrong_columns(tmp_path, caplog):
    assert load_frame(tmp_path / "nope.parquet").empty
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"junk")
    with caplog.at_level("WARNING"):
        assert load_frame(bad).empty
    assert "bad.parquet" in caplog.text
    good = tmp_path / "good.parquet"
    OLD.to_parquet(good)
    assert len(load_frame(good)) == 2
    missing = load_frame(good, columns=("base_date", "position"))
    assert missing.empty
    assert list(missing.columns) == ["base_date", "position"]


def test_seed_file_loads():
    path = Path(__file__).resolve().parents[1] / "data" / "curves" / "zs_curve_history.parquet"
    if not path.exists():
        pytest.skip("seed data not present")
    out = load_history(path)
    assert len(out) > 4000
    assert tuple(out.columns) == HISTORY_COLUMNS
