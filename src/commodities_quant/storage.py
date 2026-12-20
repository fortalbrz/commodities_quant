"""Parquet persistence of the long curve history, with schema validation, plus generic atomic frame IO.

Schema: ``base_date`` datetime64[ns], ``contract`` str, ``maturity`` datetime64[ns], ``last_price`` float64.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from commodities_quant.models import HISTORY_COLUMNS, empty_history

logger = logging.getLogger(__name__)

_KEY = ["base_date", "contract"]


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[:, list(HISTORY_COLUMNS)].copy()
    out["base_date"] = out["base_date"].astype("datetime64[ns]")
    out["maturity"] = out["maturity"].astype("datetime64[ns]")
    out["contract"] = out["contract"].astype(str)
    out["last_price"] = out["last_price"].astype("float64")
    return out


def _schema_error(df: pd.DataFrame) -> str:
    """Describe why ``df`` violates the history schema ('' if valid)."""
    if list(df.columns) != list(HISTORY_COLUMNS):
        return f"columns {list(df.columns)} != {list(HISTORY_COLUMNS)}"
    checks = {
        "base_date": str(df["base_date"].dtype) == "datetime64[ns]",
        "contract": pd.api.types.is_string_dtype(df["contract"]) or df["contract"].empty,
        "maturity": str(df["maturity"].dtype) == "datetime64[ns]",
        "last_price": str(df["last_price"].dtype) == "float64",
    }
    bad = [c for c, ok in checks.items() if not ok]
    return f"bad dtypes for {bad}" if bad else ""


def save_frame(df: pd.DataFrame, path: Path | str) -> bool:
    """Write any frame to parquet atomically (``<file>.tmp`` then replace), creating parent directories.

    Args:
        df: Frame to write (any schema; the index is dropped).
        path: Destination parquet file.

    Returns:
        True if written; False (and a logged warning) if the write failed. No partial file is left behind.
    """
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(tmp, engine="pyarrow", index=False)
        tmp.replace(target)
    except Exception as exc:
        logger.warning("storage: could not write %s: %s", target, exc)
        tmp.unlink(missing_ok=True)
        return False
    return True


def load_frame(path: Path | str, columns: tuple[str, ...] | list[str] | None = None) -> pd.DataFrame:
    """Read a parquet file written by :func:`save_frame`.

    Args:
        path: Parquet file.
        columns: Required columns (returned in this order); ``None`` returns every column.

    Returns:
        The frame; an empty frame (with ``columns`` when given) if the file is missing, unreadable or lacks a
        required column (logged).
    """
    source = Path(path)
    empty = pd.DataFrame(columns=list(columns or []))
    if not source.exists():
        return empty
    try:
        df = pd.read_parquet(source, engine="pyarrow")
    except Exception as exc:
        logger.warning("storage: could not read %s: %s", source, exc)
        return empty
    if columns is None:
        return df.reset_index(drop=True)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        logger.warning("storage: %s lacks columns %s", source, missing)
        return empty
    return df.loc[:, list(columns)].reset_index(drop=True)


def _unreadable_reason(target: Path) -> str:
    """Why an EXISTING history file cannot be loaded ('' if it is missing or valid)."""
    if not target.exists():
        return ""
    try:
        existing = pd.read_parquet(target, engine="pyarrow")
    except Exception as exc:
        return f"unreadable ({exc})"
    err = _schema_error(existing)
    return f"invalid schema ({err})" if err else ""


def save_history(df: pd.DataFrame, path: Path | str, *, force: bool = False) -> bool:
    """Validate and write the history to parquet (atomic replace), creating parent directories.

    Writers merge into the stored file (``merge_history(load_history(path), new)``) and ``load_history`` returns an
    empty frame for an unreadable file, so overwriting such a file would silently replace the whole accumulated
    history with only the new rows. An existing target that cannot be read or fails the schema is therefore kept
    unless ``force`` is set.

    Args:
        df: History frame with the exact schema.
        path: Destination parquet file.
        force: Overwrite an existing target even if it is unreadable or invalid.

    Returns:
        True if written; False (and a logged warning) if the schema is invalid, the existing target is unreadable
        (without ``force``) or the write failed.
    """
    target = Path(path)
    err = _schema_error(df)
    if err:
        logger.warning("storage: refusing to save %s: %s", target, err)
        return False
    reason = "" if force else _unreadable_reason(target)
    if reason:
        logger.warning("storage: refusing to overwrite %s: existing file is %s; use force=True", target, reason)
        return False
    return save_frame(df, target)


def load_history(path: Path | str) -> pd.DataFrame:
    """Read the history parquet, validating the schema.

    Args:
        path: Parquet file written by :func:`save_history`.

    Returns:
        The history; an empty correctly-typed frame if the file is missing, unreadable or invalid.
    """
    source = Path(path)
    if not source.exists():
        return empty_history()
    try:
        df = pd.read_parquet(source, engine="pyarrow")
    except Exception as exc:
        logger.warning("storage: could not read %s: %s", source, exc)
        return empty_history()
    err = _schema_error(df)
    if err:
        logger.warning("storage: invalid schema in %s: %s", source, err)
        return empty_history()
    return df.reset_index(drop=True)


def merge_history(old: pd.DataFrame, new: pd.DataFrame, prefer: Literal["new", "old"] = "new") -> pd.DataFrame:
    """Combine two histories, de-duplicating on (base_date, contract).

    Args:
        old: Existing history.
        new: Fresh history.
        prefer: Which side wins on (base_date, contract) conflicts: ``"new"`` (default) or ``"old"``.

    Returns:
        Merged frame sorted by (base_date, maturity, contract) with a clean index.
    """
    parts = [_coerce(d) for d in (old, new) if not d.empty]
    if not parts:
        return empty_history()
    keep = "first" if prefer == "old" else "last"
    merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=_KEY, keep=keep)
    return _coerce(merged.sort_values(["base_date", "maturity", "contract"]).reset_index(drop=True))
