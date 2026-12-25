"""Settlement curves from Databento (paid): CME Globex futures from June 2010, dataset ``GLBX.MDP3``.

Nothing here decides to spend: :meth:`DatabentoProvider.quote` asks the price and
:func:`commodities_quant.vendor_services.fetch_paid` compares it with the caller's limit before
:meth:`DatabentoProvider.curve_history` downloads. Pieces are saved as received and never bought twice.

The client is imported on first use (extra ``databento``) and the key comes from ``DATABENTO_API_KEY``.
"""

from __future__ import annotations

import datetime as dt
import importlib
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from commodities_quant.contracts import CODE_MONTHS, ContractSpec
from commodities_quant.errors import ConfigError, DependencyError
from commodities_quant.models import HISTORY_COLUMNS, empty_history

logger = logging.getLogger(__name__)

#: Environment variable of the key.
DATABENTO_KEY = "DATABENTO_API_KEY"
DATASET = "GLBX.MDP3"
#: Exchanges the dataset covers.
EXCHANGES = frozenset({"CBOT", "CME", "NYMEX", "COMEX"})
SCHEMAS = ("definition", "statistics")
#: First day of the dataset.
FIRST_DAY = dt.date(2010, 6, 6)
_SETTLEMENT, _FINAL, _INTRADAY, _DELETED = 3, 1, 8, 2


@dataclass(frozen=True)
class Piece:
    """One request: a schema of one product over part of a year, and the file that keeps the answer."""

    request: dict[str, str]
    path: Path


@dataclass(frozen=True)
class Quote:
    """What a download would cost.

    Attributes:
        usd: Price in US dollars of the pieces that are not on disk yet.
        pieces: Every piece the download needs.
    """

    usd: float
    pieces: tuple[Piece, ...]


def read_dbn(path: Path) -> pd.DataFrame:
    """A saved piece as a frame, indexed by reception time (UTC), prices as floats.

    Args:
        path: The file.

    Returns:
        The records.
    """
    return _module().DBNStore.from_file(path).to_df()


def _module() -> Any:
    try:
        return importlib.import_module("databento")
    except ImportError as exc:
        raise DependencyError("Databento needs its client: pip install 'commodities-quant[databento]'") from exc


class DatabentoProvider:
    """Provider of settlement curves (see :mod:`commodities_quant.providers.base`)."""

    name = "databento"

    def __init__(
        self,
        cache_dir: str | Path,
        client: Any = None,
        reader: Callable[[Path], pd.DataFrame] = read_dbn,
        settle_days: int = 7,
    ) -> None:
        """Create the provider; the client is built on the first request.

        Args:
            cache_dir: Folder of the saved pieces.
            client: Object with the vendor's ``metadata`` and ``timeseries`` (tests).
            reader: Reads one saved piece (tests).
            settle_days: Days after a session in which its final settlement can still arrive (before November 2015 it
                came the next Sunday).
        """
        self._dir = Path(cache_dir)
        self._given = client
        self._read = reader
        self._settle_days = settle_days

    def _client(self) -> Any:
        if self._given is None:
            key = os.environ.get(DATABENTO_KEY, "").strip()
            if not key:
                raise ConfigError(f"{DATABENTO_KEY} is not set (sdk_quick_start.md, chapter 16)")
            self._given = _module().Historical(key)
        return self._given

    def _pieces(self, spec: ContractSpec, start: dt.date, end: dt.date) -> tuple[Piece, ...]:
        if spec.exchange not in EXCHANGES:
            raise ConfigError(f"databento: {spec.root} trades on {spec.exchange}; only {', '.join(sorted(EXCHANGES))}")
        limit = pd.Timestamp(self._client().metadata.get_dataset_range(dataset=DATASET)["end"]).floor("s")
        wanted = pd.Timestamp(end, tz="UTC") + pd.Timedelta(self._settle_days + 1, "D")
        last = min(limit, wanted)
        out = []
        for schema in SCHEMAS:
            begin = max(start, FIRST_DAY)
            while pd.Timestamp(begin, tz="UTC") < last:
                turn = dt.date(begin.year + 1, 1, 1)
                stop = min(last, pd.Timestamp(turn, tz="UTC"))
                until = stop.date().isoformat() if stop == stop.normalize() else stop.isoformat()
                request = {"dataset": DATASET, "symbols": f"{spec.root}.FUT", "stype_in": "parent", "schema": schema,
                           "start": begin.isoformat(), "end": until}  # fmt: skip
                name = f"{spec.root}_{schema}_{begin:%Y%m%d}_{stop:%Y%m%dT%H%M%S}.dbn.zst"
                out.append(Piece(request, self._dir / name))
                begin = turn
        return tuple(out)

    def quote(self, spec: ContractSpec, start: dt.date, end: dt.date) -> Quote:
        """The price of the pieces that are not on disk (the question is free).

        Args:
            spec: The product.
            start: First base date.
            end: Last base date.

        Returns:
            The quote. ``ConfigError`` without a key or for a product of another exchange, ``DependencyError`` without
            the client; errors of the vendor pass through.
        """
        pieces = self._pieces(spec, start, end)
        client = self._client()
        usd = sum(float(client.metadata.get_cost(**p.request)) for p in pieces if not p.path.exists())
        return Quote(float(usd), pieces)

    def curve_history(self, spec: ContractSpec, start: dt.date, end: dt.date) -> pd.DataFrame:
        """Settlement curves of ``spec``; BUYS every piece that is not on disk.

        Args:
            spec: The product.
            start: First base date.
            end: Last base date.

        Returns:
            History frame (empty when the vendor has no settlement in the range).
        """
        return self.download(spec, self._pieces(spec, start, end), start, end)

    def download(self, spec: ContractSpec, pieces: tuple[Piece, ...], start: dt.date, end: dt.date) -> pd.DataFrame:
        """Buy the missing ``pieces`` of a quote and read them all.

        Args:
            spec: The product.
            pieces: Of :meth:`quote`: exactly what was priced.
            start: First base date kept.
            end: Last base date kept.

        Returns:
            History frame.
        """
        frames: dict[str, list[pd.DataFrame]] = {s: [] for s in SCHEMAS}
        for piece in pieces:
            if not piece.path.exists():
                self._buy(piece)
            frames[piece.request["schema"]].append(self._read(piece.path))
        if not all(frames.values()):
            return empty_history()
        history = settlement_history(pd.concat(frames["definition"]), pd.concat(frames["statistics"]), spec)
        inside = history["base_date"].between(pd.Timestamp(start), pd.Timestamp(end))
        return history[inside].reset_index(drop=True)

    def _buy(self, piece: Piece) -> None:
        piece.path.parent.mkdir(parents=True, exist_ok=True)
        part = piece.path.with_name(piece.path.name + ".part")
        part.unlink(missing_ok=True)  # the client refuses an existing file
        logger.info("databento: downloading %s", piece.path.name)
        self._client().timeseries.get_range(**piece.request, path=str(part))
        part.replace(piece.path)


def settlement_history(definitions: pd.DataFrame, statistics: pd.DataFrame, spec: ContractSpec) -> pd.DataFrame:
    """Settlements of the outright futures, one per session and contract.

    The final price wins over a preliminary one, and among equals the last published. An instrument number is matched to
    the definition in force when the statistic was published, because numbers are reused.

    Args:
        definitions: Records of the ``definition`` schema, indexed by reception time.
        statistics: Records of the ``statistics`` schema, indexed by reception time.
        spec: The product.

    Returns:
        Frame with ``HISTORY_COLUMNS``.
    """
    names = _outrights(definitions, spec)
    keep = (
        (statistics["stat_type"].astype(int) == _SETTLEMENT)
        & statistics["ts_ref"].notna()
        & statistics["price"].notna()
        & (statistics["stat_flags"].astype(int) & _INTRADAY == 0)
    )
    if "update_action" in statistics:
        keep &= pd.to_numeric(statistics["update_action"], errors="coerce") != _DELETED
    stats = pd.DataFrame({
        "seen": _times(statistics.index[keep]),
        "instrument_id": statistics.loc[keep, "instrument_id"].to_numpy(dtype="int64"),
        "base_date": _times(statistics.loc[keep, "ts_ref"]).normalize(),
        "last_price": statistics.loc[keep, "price"].to_numpy(dtype=float),
        "final": statistics.loc[keep, "stat_flags"].to_numpy(dtype="int64") & _FINAL,
    }).sort_values("seen", kind="stable")  # fmt: skip
    if names.empty or stats.empty:
        return empty_history()
    known = pd.merge_asof(stats, names, on="seen", by="instrument_id", direction="backward")
    ahead = pd.merge_asof(stats, names, on="seen", by="instrument_id", direction="forward")
    known = known.where(known["contract"].notna(), ahead)  # published before the first definition of the download
    known = known[known["contract"].notna() & (known["base_date"] <= known["expires"])]
    if known.empty:
        return empty_history()
    known = known.sort_values(["base_date", "contract", "final", "seen"], kind="stable")
    known = known.drop_duplicates(["base_date", "contract"], keep="last")
    maturity = {c: pd.Timestamp(spec.maturity(c)) for c in known["contract"].unique()}
    out = known.assign(maturity=known["contract"].map(maturity)).sort_values(["base_date", "maturity"])
    return out[list(HISTORY_COLUMNS)].astype({"last_price": float}).reset_index(drop=True)


def _times(values: Any) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).tz_localize(None).as_unit("ns")


def _outrights(definitions: pd.DataFrame, spec: ContractSpec) -> pd.DataFrame:
    """Definitions of single futures: ``seen, instrument_id, contract, expires``, sorted by time."""
    rows = definitions[(definitions["instrument_class"].astype(str) == "F") & definitions["expiration"].notna()]
    expires = _times(rows["expiration"]).normalize()
    codes = [_code(str(s), d.year, spec) for s, d in zip(rows["raw_symbol"], expires, strict=True)]
    out = pd.DataFrame({
        "seen": _times(rows.index),
        "instrument_id": rows["instrument_id"].to_numpy(dtype="int64"),
        "contract": pd.Series(codes, dtype=object).to_numpy(),
        "expires": expires,
    })  # fmt: skip
    return out[out["contract"].notna()].sort_values("seen", kind="stable")


def _code(symbol: str, expiry_year: int, spec: ContractSpec) -> str | None:
    """``ZSF7`` expiring in 2027 -> ``ZSF27``; None for another product or an unlisted month.

    The delivery year is the expiry year or, for contracts that expire before their month (CL), the next one.
    """
    match = re.fullmatch(rf"{re.escape(spec.root)}([FGHJKMNQUVXZ])(\d{{1,2}})", symbol)
    if match is None or CODE_MONTHS[match[1]] not in spec.months:
        return None
    digits = match[2]
    for year in (expiry_year, expiry_year + 1):
        if str(year).endswith(digits):
            return f"{spec.root}{match[1]}{year % 100:02d}"
    return None
