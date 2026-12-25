"""Local HTTP API over :mod:`commodities_quant.services` (extra ``api``: FastAPI + uvicorn).

The server binds ``127.0.0.1`` only. Routes live under ``/v1``; frames are returned as records with ISO dates and
NaN / infinity as ``null``. Errors are ``{"error": <exception type>, "detail": <message>}``: 400 for configuration,
unit, contract and backend errors, 404 for absent stored data, 422 for invalid requests, 501 for a missing optional
dependency and 500 (``"internal error"``, details only in the log) for anything else.

Importing this module without the extra raises :class:`~commodities_quant.errors.DependencyError`; the rest of the
package never imports it.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict
from typing import Annotated, Any, ClassVar, Literal, Self, cast

import numpy as np
import pandas as pd

from commodities_quant import __version__
from commodities_quant.backend import array_module, gpu_available
from commodities_quant.cointegration import JOHANSEN_MAX_SERIES
from commodities_quant.config import Settings, load_settings
from commodities_quant.errors import (
    BackendError,
    CommoditiesQuantError,
    ConfigError,
    ContractError,
    DataNotFoundError,
    DependencyError,
    LicenseError,
)
from commodities_quant.ml import MIN_TRAIN_ROWS
from commodities_quant.option_models import AMERICAN_MODELS, TREE_STEPS, price_option, resolve_model
from commodities_quant.parameters import Parameters, configured, defaults_for
from commodities_quant.regime import MAX_STATES, MIN_FIT_ROWS
from commodities_quant.risk_models import MAX_FHS_CELLS
from commodities_quant.rolls import MAX_DEPTH
from commodities_quant.services import MAX_BOOTSTRAP, MAX_K_AR_DIFF, MAX_LAG
from commodities_quant.validation import MAX_BLOCKS

try:
    import uvicorn
    from fastapi import FastAPI, Query, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import AfterValidator, BaseModel, Field, model_validator
    from starlette.exceptions import HTTPException as StarletteHTTPException
except ImportError as exc:  # pragma: no cover - exercised by a test that hides fastapi
    raise DependencyError("the HTTP API needs the api extra: pip install 'commodities-quant[api]'") from exc

logger = logging.getLogger(__name__)

Day = Annotated[dt.date | None, Query(description="ISO date, e.g. 2026-12-08.")]
Depth = Annotated[int | None, Query(ge=1, le=MAX_DEPTH, description="Roll-cycle depth: 1 = front.")]
Bucket = Literal["month", "week", "dayofyear"]
Sizing = Literal["per_asset", "equal", "inverse_vol", "risk_parity", "hrp"]
OptionModel = Literal["black76", "bachelier", "baw", "bjs", "tree"]
ExerciseStyle = Literal["european", "american"]
QuoteModel = Literal["black76", "baw", "bjs", "tree"]

Device = Literal["cpu", "gpu", "auto"] | None

#: Largest window (rows) and horizon (days) a request may ask for.
MAX_WINDOW = 10_000
MAX_HORIZON = 1_000
#: Dates a request may carry (pandas holds 1677-09-22..2262-04-11; a placeholder such as 9999-12-31 is refused).
FIRST_DATE, LAST_DATE = dt.date(1900, 1, 1), dt.date(2200, 12, 31)


def _in_range(day: dt.date) -> dt.date:
    if not FIRST_DATE <= day <= LAST_DATE:
        raise ValueError(f"date must be between {FIRST_DATE} and {LAST_DATE}, got {day}")
    return day


BodyDate = Annotated[dt.date, AfterValidator(_in_range)]
BodyDepth = Annotated[int, Field(ge=1, le=MAX_DEPTH)]
Rows = Annotated[int, Field(ge=1, le=MAX_WINDOW)]

#: Request size limits (422 beyond).
MAX_ELEMENTS = 10**6
MAX_TAIL_SIMS = 10**5
MAX_AMERICAN_PRICES = 10**5  # the baw and bjs formulas cost about 50 us an element, vectorised
#: Prices per element when an American model also returns Greeks (central differences).
AMERICAN_GREEKS_PRICES = 8
#: Prices an American implied vol takes, about (a bracketed search).
AMERICAN_VOL_PRICES = 15
MAX_TREE_STEPS = 2_000
MAX_TREE_WORK = 500_000  # prices x steps of one request: a tree is a loop (about 8 ms a price at 500 steps)
MAX_PATHS = 10**7
MAX_COMBINATIONS = 10**4
#: Replicates x combinations of one ``/v1/validate`` request (each such array is 8 bytes a cell).
MAX_BOOT_CELLS = 2 * 10**7
MAX_PORTFOLIO_ROWS = 10**4

HOST = "127.0.0.1"

#: Exception type -> HTTP status, most specific first.
STATUS: tuple[tuple[type[Exception], int], ...] = (
    (DataNotFoundError, 404),
    (LicenseError, 403),
    (DependencyError, 501),
    (ConfigError, 400),  # includes UnitError
    (ContractError, 400),
    (BackendError, 400),
)


Asset = Annotated[str, Field(min_length=1, max_length=64)]


#: Parameters of the application that is answering (set for each request).
_PARAMETERS: ContextVar[Parameters | None] = ContextVar("parameters", default=None)


class _Body(BaseModel):
    """A request body whose missing fields take the configured value before they are checked."""

    _section: ClassVar[str] = ""

    def __init_subclass__(cls, section: str, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._section = section

    @model_validator(mode="before")
    @classmethod
    def _configured(cls, data: Any) -> Any:
        parameters = _PARAMETERS.get()
        if parameters is None or not isinstance(data, dict):
            return data
        return {**defaults_for(parameters, cls._section, cls.model_fields), **data}


class LeadLagBody(_Body, section="leadlag"):
    """``POST /v1/leadlag``: :func:`~commodities_quant.services.leadlag_run` arguments (positive lag: x leads)."""

    x: Asset
    y: Asset
    max_lag: int = Field(10, ge=1, le=MAX_LAG)
    depth: BodyDepth = 1


class CointBody(_Body, section="coint"):
    """``POST /v1/cointegration``: :func:`~commodities_quant.services.coint_run` arguments (stored levels)."""

    assets: list[Asset] = Field(min_length=2, max_length=JOHANSEN_MAX_SERIES)
    det_order: Literal[0, 1] = 0
    k_ar_diff: int | None = Field(None, ge=0, le=MAX_K_AR_DIFF)
    bootstrap: int = Field(399, ge=0, le=MAX_BOOTSTRAP)
    seed: int = Field(0, ge=0)
    hedge: Literal["dols", "fmols", "ccr", "ols", "johansen"] = "dols"
    depth: BodyDepth = 1
    device: Device = None


class UnitRootBody(_Body, section="unitroot"):
    """``POST /v1/unitroot``: :func:`~commodities_quant.services.unitroot_run` arguments."""

    asset: Asset
    on: Literal["levels", "returns"] = "levels"
    trend: Literal["c", "ct"] = "c"
    depth: BodyDepth = 1


class DeseasonBody(_Body, section="deseason"):
    """``POST /v1/deseasonalize``: :func:`~commodities_quant.services.deseason_run` arguments (stored levels)."""

    asset: Asset
    method: Literal["harmonic", "mstl", "uc"] = "harmonic"
    harmonics: int | None = Field(None, ge=1, le=12)
    depth: BodyDepth = 1


#: Most harmonics of a Sørensen fit per request (each adds two parameters to the likelihood).
SORENSEN_MAX_HARMONICS = 2


class CurveSeasonBody(_Body, section="curve_season"):
    """``POST /v1/curve-seasonality``: :func:`~commodities_quant.services.curve_season_run` arguments."""

    root: Asset
    basis: Literal["months", "fourier"] = "months"
    harmonics: int = Field(2, ge=1, le=6)
    model: Literal["premium", "sorensen"] = "premium"
    max_tau: float = Field(2.0, ge=0.25, le=5.0)

    @model_validator(mode="after")
    def _sorensen_size(self) -> CurveSeasonBody:
        if self.model == "sorensen" and self.harmonics > SORENSEN_MAX_HARMONICS:
            raise ValueError(f"the sorensen model takes at most {SORENSEN_MAX_HARMONICS} harmonics per request")
        return self


class BacktestBody(_Body, section="backtest"):
    """``POST /v1/backtest``: :func:`~commodities_quant.services.backtest_run` arguments."""

    signal: str
    assets: list[str] = Field(min_length=1, max_length=1000)
    lookback: int | None = Field(None, ge=1, le=MAX_WINDOW)
    skip: int = Field(21, ge=0, le=MAX_WINDOW)
    target: float = Field(0.10, gt=0)
    vol_window: int = Field(60, ge=2, le=MAX_WINDOW)
    cost_bps: float = Field(2.0, ge=0)
    by: Bucket = "month"
    min_years: int = Field(3, ge=1, le=200)
    depth: BodyDepth = 1
    sizing: Sizing = "per_asset"
    cov_window: int = Field(252, ge=2, le=MAX_WINDOW)
    buffer: float = Field(0.0, ge=0, lt=1)
    max_gross: float | None = Field(None, gt=0)
    roll_days: int = Field(1, ge=1, le=MAX_WINDOW)
    roll_cost: float = Field(1.0, ge=0)
    limit_pct: float | None = Field(None, gt=0)
    slip_sigma: float = Field(0.0, ge=0)
    flip: bool = False
    include_daily: bool = False


class RegimeBody(_Body, section="regime"):
    """``POST /v1/regime``: :func:`~commodities_quant.services.regime_run` arguments."""

    asset: Asset
    n_states: int = Field(2, ge=2, le=MAX_STATES)
    fit_rows: int | None = Field(None, ge=MIN_FIT_ROWS, le=MAX_WINDOW)
    k: float = Field(0.5, ge=0)
    h: float = Field(5.0, gt=0)
    depth: BodyDepth = 1
    include_daily: bool = False


class MLBody(_Body, section="ml"):
    """``POST /v1/ml``: :func:`~commodities_quant.services.ml_run` arguments."""

    assets: list[Asset] = Field(min_length=1, max_length=1000)
    features: list[Literal["carry", "hedging", "speculative", "inventory"]] = Field([], max_length=4)
    horizon: int = Field(5, ge=1, le=MAX_HORIZON)
    train_rows: int | None = Field(None, ge=MIN_TRAIN_ROWS, le=MAX_WINDOW)
    step: int = Field(63, ge=1, le=MAX_WINDOW)
    alpha: float = Field(10.0, ge=0)
    depth: BodyDepth = 1
    include_daily: bool = False


class SweepBody(_Body, section="sweep"):
    """``POST /v1/sweep``: :func:`~commodities_quant.services.sweep_run` arguments."""

    assets: list[str] = Field(min_length=1, max_length=1000)
    lookbacks: list[Rows] = Field([63, 126, 252], min_length=1)
    skips: list[Annotated[int, Field(ge=0, le=MAX_WINDOW)]] = Field([21], min_length=1)
    vol_windows: list[Annotated[int, Field(ge=2, le=MAX_WINDOW)]] = Field([60], min_length=1)
    target: float = Field(0.10, gt=0)
    cost_bps: float = Field(2.0, ge=0)
    device: Device = None
    depth: BodyDepth = 1

    @model_validator(mode="after")
    def _combinations(self) -> SweepBody:
        n = len(self.lookbacks) * len(self.skips) * len(self.vol_windows)
        if n > MAX_COMBINATIONS:
            raise ValueError(f"{n} combinations; at most {MAX_COMBINATIONS} per request")
        return self


class ValidateBody(SweepBody, section="validate"):
    """``POST /v1/validate``: :func:`~commodities_quant.services.validate_run` arguments (the sweep's grid and more)."""

    n_boot: int = Field(1000, ge=2, le=MAX_BOOTSTRAP)
    mean_block: float | None = Field(None, gt=0, le=MAX_WINDOW)
    n_blocks: int = Field(16, ge=4, le=MAX_BLOCKS)
    seed: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _bootstrap_work(self) -> ValidateBody:
        cells = len(self.lookbacks) * len(self.skips) * len(self.vol_windows) * self.n_boot
        if cells > MAX_BOOT_CELLS:
            raise ValueError(f"{cells} replicate x combination cells; at most {MAX_BOOT_CELLS} per request")
        return self


def _american_work(model: str, count: int, each: int, steps: int, what: str) -> None:
    """Refuse a request whose American prices would hold the server.

    Raises:
        ValueError: Above ``MAX_AMERICAN_PRICES`` prices, or ``MAX_TREE_WORK`` prices x steps of the tree.
    """
    if model not in AMERICAN_MODELS:
        return
    prices = count * each
    if prices > MAX_AMERICAN_PRICES:
        raise ValueError(f"{prices} prices ({what}); at most {MAX_AMERICAN_PRICES} per request for the {model} model")
    if model == "tree" and prices * steps > MAX_TREE_WORK:
        raise ValueError(f"{prices} prices x {steps} steps; at most {MAX_TREE_WORK} for the tree model")


class PriceBody(_Body, section="price_option"):
    """``POST /v1/options/price``: option inputs, scalars or equal-length lists.

    ``model``: ``black76`` and ``bachelier`` (normal vol, negative prices allowed) are European; ``baw``, ``bjs`` and
    ``tree`` (``steps``) are American. ``style`` alone picks ``black76`` or ``baw``; neither means ``black76``
    (``[parameters.price_option]`` can change these). A model that does not price the style is refused.
    """

    f: float | list[float]
    k: float | list[float]
    t: float | list[float]
    sigma: float | list[float]
    r: float | list[float] = 0.0
    is_call: bool | list[bool] = True
    greeks: bool = False
    device: Device = None
    model: OptionModel | None = None
    style: ExerciseStyle | None = None
    steps: int = Field(TREE_STEPS, ge=1, le=MAX_TREE_STEPS)

    @model_validator(mode="after")
    def _lengths(self) -> PriceBody:
        try:
            defaults = (_PARAMETERS.get() or {}).get("price_option")
            model, _ = resolve_model(self.model, self.style, defaults)
        except ConfigError as exc:
            raise ValueError(str(exc)) from exc
        self.model = cast("OptionModel", model)
        lengths = {len(v) for v in (self.f, self.k, self.t, self.sigma, self.r, self.is_call) if isinstance(v, list)}
        if lengths and max(lengths) > MAX_ELEMENTS:
            raise ValueError(f"at most {MAX_ELEMENTS} elements per array")
        each = AMERICAN_GREEKS_PRICES if self.greeks else 1
        _american_work(model, max(lengths, default=1), each, self.steps,
                       f"{AMERICAN_GREEKS_PRICES} per element with Greeks")  # fmt: skip
        if model == "tree" and self.greeks and self.steps < 3:
            raise ValueError("tree Greeks need steps >= 3")
        if len(lengths - {1}) > 1:
            raise ValueError(f"lists must have equal lengths (or length 1), got {sorted(lengths)}")
        return self


class QuoteRow(BaseModel):
    """One option quote (:data:`~commodities_quant.options.QUOTE_COLUMNS`, optional ``forward`` and ``rate``)."""

    base_date: BodyDate
    underlying: str
    contract: str
    expiry: BodyDate
    strike: float
    kind: str
    price: float
    forward: float | None = None
    rate: float | None = None


class _Quotes(_Body, section="iv"):
    """Quote rows and how to read them: ``black76`` (European), or ``baw``, ``bjs``, ``tree`` (American)."""

    quotes: list[QuoteRow] = Field(min_length=1, max_length=MAX_ELEMENTS)
    rate: float = 0.0
    model: QuoteModel = "black76"
    steps: int = Field(TREE_STEPS, ge=1, le=MAX_TREE_STEPS)

    @model_validator(mode="after")
    def _work(self) -> Self:
        _american_work(self.model, len(self.quotes), AMERICAN_VOL_PRICES, self.steps,
                       f"{AMERICAN_VOL_PRICES} per quote")  # fmt: skip
        return self


class QuotesBody(_Quotes, section="iv"):
    """``POST /v1/options/iv``: quote rows."""

    device: Device = None


class Grid(BaseModel):
    """Points at which to evaluate a surface: every ``(t, k)`` pair."""

    k: list[float] = Field(min_length=1, max_length=1000)
    t: list[float] = Field(min_length=1, max_length=1000)


class SurfaceBody(_Quotes, section="iv"):
    """``POST /v1/options/surface``: quote rows of one date and root, and an optional grid."""

    grid: Grid | None = None


class PositionRow(BaseModel):
    """One position (:data:`~commodities_quant.risk.PORTFOLIO_COLUMNS`, optional ``vol`` and ``rate``)."""

    underlying: str
    kind: str
    strike: float | None = None
    expiry: BodyDate | None = None
    quantity: float
    forward: float
    vol: float | None = None
    rate: float | None = None


class TailRiskBody(_Body, section="tail_risk"):
    """``POST /v1/risk/tail``: :func:`~commodities_quant.services.tail_risk_run` arguments."""

    roots: list[Asset] = Field(min_length=1, max_length=1000)
    weights: dict[str, float] | None = None
    method: Literal["all", "historical", "normal", "fhs", "evt", "garch_t"] = "all"
    dist: Literal["normal", "t"] = "normal"
    level: float = Field(0.99, gt=0, lt=1)
    horizon: int = Field(1, ge=1, le=MAX_HORIZON)
    window: int = Field(1000, ge=2, le=MAX_WINDOW)
    sims: int = Field(10_000, ge=1, le=MAX_TAIL_SIMS)
    seed: int = Field(0, ge=0)
    backtest: bool = True

    @model_validator(mode="after")
    def _cells(self) -> TailRiskBody:
        if self.method in {"all", "fhs", "garch_t"} and self.sims * self.horizon > MAX_FHS_CELLS:
            raise ValueError(f"sims * horizon = {self.sims * self.horizon} cells; at most {MAX_FHS_CELLS}")
        return self


class RiskBody(_Body, section="risk"):
    """``POST /v1/risk``: :func:`~commodities_quant.services.risk_run` arguments."""

    portfolio: list[PositionRow] = Field(min_length=1, max_length=MAX_PORTFOLIO_ROWS)
    method: Literal["all", "historical", "parametric", "mc"] = "all"
    level: float = Field(0.99, gt=0, lt=1)
    horizon: int = Field(1, ge=1, le=MAX_HORIZON)
    window: int = Field(500, ge=2, le=MAX_WINDOW)
    paths: int = Field(100_000, ge=1, le=MAX_PATHS)
    seed: int = Field(0, ge=0)
    as_of: BodyDate | None = None
    device: Device = None


def _rows(models: list[Any], optional: tuple[str, ...]) -> pd.DataFrame:
    """Request rows as a frame; an ``optional`` column null in every row is left out, as in a file without it."""
    frame = pd.DataFrame([m.model_dump() for m in models])
    empty = [c for c in optional if c in frame.columns and frame[c].isna().all()]
    return frame.drop(columns=empty)


def _array(value: Any, dtype: type = float) -> Any:
    return np.asarray(value, dtype=dtype) if isinstance(value, list) else value


def jsonable(value: Any) -> Any:
    """``value`` with NumPy / pandas scalars and arrays made plain JSON (NaN, infinity and NaT -> None).

    Args:
        value: A scalar, mapping, sequence, NumPy array or pandas object.

    Returns:
        The JSON-ready value.
    """
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, pd.DataFrame):
        return to_records(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())  # 0-d -> scalar
    if isinstance(value, (pd.Series, pd.Index, list, tuple)):
        return [jsonable(v) for v in list(value)]
    return _scalar(value)


def _scalar(value: Any) -> Any:
    """A scalar made plain JSON: ISO dates, Python numbers, NaN / infinity / NaT -> None."""
    if value is None or value is pd.NaT:
        out = None
    elif isinstance(value, (pd.Timestamp, dt.datetime)):
        stamp = pd.Timestamp(value)
        out = stamp.date().isoformat() if stamp == stamp.normalize() else stamp.isoformat()
    elif isinstance(value, dt.date):
        out = value.isoformat()
    else:
        out = value.item() if isinstance(value, np.generic) else value
        if isinstance(out, float) and not math.isfinite(out):
            out = None
    return out


def to_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """A frame as a list of JSON-ready records.

    Args:
        frame: Any frame.

    Returns:
        One dict per row, keyed by column name.
    """
    columns = [str(c) for c in frame.columns]
    return [dict(zip(columns, map(jsonable, row), strict=True)) for row in frame.itertuples(index=False, name=None)]


def _error(status: int, kind: str, detail: str) -> JSONResponse:
    return JSONResponse({"error": kind, "detail": detail}, status_code=status)


def _respond(request: Request, exc: Exception) -> JSONResponse:
    """The error response for any exception (one handler, registered for every type)."""
    if isinstance(exc, RequestValidationError):
        detail = "; ".join(f"{'.'.join(map(str, e.get('loc', ())))}: {e.get('msg', '')}" for e in exc.errors())
        return _error(422, "ValidationError", detail or "invalid request")
    if isinstance(exc, StarletteHTTPException):
        return _error(exc.status_code, "HTTPError", str(exc.detail))
    if isinstance(exc, CommoditiesQuantError):
        for kind, status in STATUS:
            if isinstance(exc, kind):
                return _error(status, type(exc).__name__, str(exc))
    logger.error("unexpected error on %s %s", request.method, request.url.path, exc_info=exc)
    return _error(500, "InternalError", "internal error")


def _install_handlers(app: FastAPI) -> None:
    for kind in (CommoditiesQuantError, RequestValidationError, StarletteHTTPException, Exception):
        app.add_exception_handler(kind, _respond)


def create_app(settings: Settings | None = None) -> FastAPI:
    """The FastAPI application over ``settings`` (default: :func:`~commodities_quant.config.load_settings`).

    Args:
        settings: Configuration.

    Returns:
        The application; serve it with :func:`serve` or any ASGI server bound to ``127.0.0.1``.
    """
    from commodities_quant import services

    cfg = settings if settings is not None else load_settings()
    app = FastAPI(title="commodities-quant", version=__version__, docs_url="/docs", redoc_url=None)
    _install_handlers(app)

    @app.middleware("http")
    async def with_parameters(request: Request, call_next: Any) -> Any:
        _PARAMETERS.set(cfg.parameters)
        return await call_next(request)

    def chosen(section: str, key: str, value: Any) -> Any:
        """A query value, or the configured one when it was left out."""
        return value if value is not None else cfg.parameters[section][key]

    def free_prices() -> None:
        """Refuse a route that would return prices of a paid vendor."""
        if cfg.data_source != "free":
            raise LicenseError(
                f"prices of {cfg.data_source} are licensed and are not served; ask for a computed result"
            )

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        try:
            device = "gpu" if array_module(cfg.device).__name__ == "cupy" else "cpu"
        except BackendError:
            device = "cpu"
        return {"status": "ok", "version": __version__, "device": device, "gpu_available": gpu_available()}

    @app.get("/v1/instruments")
    def instruments() -> dict[str, Any]:
        return {"instruments": to_records(services.instruments_table(cfg))}

    @app.get("/v1/spreads")
    def spreads() -> dict[str, Any]:
        return {"spreads": to_records(services.spreads_table(cfg))}

    @app.get("/v1/history/{root}")
    def history(root: str, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spec(root)
        free_prices()
        rows = services.history(cfg, spec.root, start=start, end=end)
        return {"root": spec.root, "unit": spec.unit, "currency": spec.currency, "rows": to_records(rows)}

    @app.get("/v1/curves/{root}")
    def curves(root: str, date: Day = None, backfilled: bool = False) -> dict[str, Any]:
        free_prices()
        view = services.curve(cfg, root, date=date, backfilled=backfilled)
        return {
            "root": view.root,
            "base_date": jsonable(view.base_date),
            "unit": view.unit,
            "currency": view.currency,
            "rows": to_records(view.rows),
        }

    @app.get("/v1/continuous/{root}")
    def continuous(root: str, depth: Depth = None, start: Day = None, end: Day = None) -> dict[str, Any]:
        depth = chosen("continuous", "depth", depth)
        spec = cfg.spec(root)
        free_prices()
        rows = services.continuous(cfg, spec.root, depth=depth, start=start, end=end)
        return {"root": spec.root, "unit": spec.unit, "depth": depth, "rows": to_records(rows)}

    @app.get("/v1/carry/{root}")
    def carry(root: str, near: Depth = None, far: Depth = None, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spec(root)
        rows = services.carry(cfg, spec.root, near=near, far=far, start=start, end=end)
        if cfg.data_source != "free":
            rows = rows.drop(columns=["near_price", "far_price"])
        return {"root": spec.root, "unit": "annualised fraction", "rows": to_records(rows)}

    @app.get("/v1/spreads/{name}/series")
    def spread_series(name: str, depth: Depth = None, start: Day = None, end: Day = None) -> dict[str, Any]:
        depth = chosen("spread", "depth", depth)
        spec = cfg.spread(name)
        free_prices()
        rows = services.spread(cfg, spec.name, depth=depth, start=start, end=end)
        return {"name": spec.name, "unit": spec.unit, "depth": depth, "rows": to_records(rows)}

    @app.get("/v1/seasonal/{target}")
    def seasonal(target: str, by: Bucket | None = None, depth: Depth = None) -> dict[str, Any]:
        by = chosen("seasonal", "by", by)
        view = services.seasonal(cfg, target, by=by, depth=depth)
        name = cfg.spread(target).name if target.strip().lower() in cfg.spreads else cfg.spec(target).root
        return {"target": name, "series": view.label, "unit": view.unit, "by": by,
                "rows": to_records(view.profile.reset_index())}  # fmt: skip

    _compute_routes(app, cfg)
    return app


def _compute_routes(app: FastAPI, cfg: Settings) -> None:
    from commodities_quant import services

    @app.post("/v1/backtest")
    def backtest(body: BacktestBody) -> dict[str, Any]:
        params = body.model_dump(exclude={"include_daily"})
        run = services.backtest_run(cfg, params.pop("signal"), params.pop("assets"), **params)
        out: dict[str, Any] = {
            "signal": body.signal.strip().lower(),
            "assets": run.assets,
            "skipped": run.skipped,
            "stats": jsonable(asdict(run.stats)) if run.stats is not None else None,
        }
        if body.include_daily:
            out["daily"] = to_records(run.result.frame) if run.result is not None else []
        return out

    @app.post("/v1/regime")
    def regime(body: RegimeBody) -> dict[str, Any]:
        params = body.model_dump(exclude={"include_daily", "asset"})
        run = services.regime_run(cfg, body.asset, **params)
        prob = run.result.prob
        out: dict[str, Any] = {
            "asset": run.asset,
            "as_of": jsonable(run.as_of),
            "fit_rows": run.fit_rows,
            "note": run.note,
            "states": to_records(run.states.reset_index()),
            "current": [jsonable(v) for v in prob.iloc[-1]] if len(prob) else [],
        }
        if body.include_daily:
            daily = prob.add_prefix("p").assign(in_sample=run.result.in_sample, shift=run.shifts["signal"])
            out["daily"] = to_records(daily.rename_axis("date").reset_index())
        return out

    @app.post("/v1/ml")
    def ml(body: MLBody) -> dict[str, Any]:
        params = body.model_dump(exclude={"include_daily", "assets", "features"})
        run = services.ml_run(cfg, body.assets, list(body.features), **params)
        res = run.result
        scores = ("ic", "rank_ic", "hit_rate", "r2_oos", "n_obs")
        out: dict[str, Any] = {
            "assets": run.assets,
            "skipped": run.skipped,
            "note": run.note,
            "train_rows": run.train_rows,
            "lookbacks": list(run.lookbacks),
            "first_prediction": jsonable(run.first_prediction),
            "out_of_sample": {k: jsonable(getattr(res, k)) for k in scores} if res is not None else None,
            "coefficients": to_records(res.coef.rename_axis("refit").reset_index()) if res is not None else [],
            "latest": {str(a): jsonable(v) for a, v in run.latest.items()},
        }
        if body.include_daily and res is not None:
            out["daily"] = to_records(res.pred.dropna(how="all").rename_axis("date").reset_index())
        return out

    @app.post("/v1/sweep")
    def sweep(body: SweepBody) -> dict[str, Any]:
        run = services.sweep_run(cfg, body.assets, body.lookbacks, body.skips, body.vol_windows, target=body.target,
                                 cost_bps=body.cost_bps, device=body.device, depth=body.depth)  # fmt: skip
        return {"assets": run.assets, "skipped": run.skipped, "rows": to_records(run.table)}

    @app.post("/v1/validate")
    def validate(body: ValidateBody) -> dict[str, Any]:
        run = services.validate_run(cfg, body.assets, body.lookbacks, body.skips, body.vol_windows, target=body.target,
                                    cost_bps=body.cost_bps, depth=body.depth, n_boot=body.n_boot,
                                    mean_block=body.mean_block, n_blocks=body.n_blocks, seed=body.seed,
                                    device=body.device)  # fmt: skip
        out: dict[str, Any] = {"assets": run.assets, "skipped": run.skipped, "verdict": None}
        if run.report is not None:
            r = run.report
            out |= {
                "verdict": r.verdict, "best": r.best, "n_trials": r.n_trials, "n_obs": r.n_obs,
                "first_row": r.first_row, "dsr": asdict(r.dsr),
                "pbo": {k: v for k, v in asdict(r.pbo).items() if not isinstance(v, np.ndarray)},
                "spa": asdict(r.spa),
                "ci": {k: v for k, v in asdict(r.ci).items() if not isinstance(v, np.ndarray)},
                "table": to_records(r.table.reset_index()),
            }  # fmt: skip
            out = jsonable(out)
        return out

    @app.post("/v1/options/price")
    def price(body: PriceBody) -> dict[str, Any]:
        args = (_array(body.f), _array(body.k), _array(body.t), _array(body.sigma), _array(body.r),
                _array(body.is_call, bool))  # fmt: skip
        value = price_option(*args, model=body.model, style=body.style, greeks=body.greeks, steps=body.steps,
                             device=cfg.device_for(body.device))  # fmt: skip
        out: dict[str, Any] = {"model": value.model, "style": value.style, "price": jsonable(value.price)}
        if value.greeks is not None:
            out["greeks"] = jsonable(value.greeks)
        return out

    @app.post("/v1/options/iv")
    def iv(body: QuotesBody) -> dict[str, Any]:
        rows = services.quotes_with_vols(
            cfg, _rows(body.quotes, ("forward", "rate")), rate=body.rate, device=body.device, model=body.model,
            steps=body.steps,
        )  # fmt: skip
        return {"rows": to_records(rows)}

    @app.post("/v1/options/surface")
    def surface(body: SurfaceBody) -> dict[str, Any]:
        rows = _rows(body.quotes, ("forward", "rate"))
        vs = services.surface_from_quotes(cfg, rows, rate=body.rate, model=body.model, steps=body.steps)
        points = [
            {"expiry": jsonable(e), "t": float(t), "k": float(k), "vol": jsonable(v)}
            for e, t, ks, vols in zip(vs.expiries, vs.t, vs.ks, vs.vols, strict=True)
            for k, v in zip(ks, vols, strict=True)
        ]
        out: dict[str, Any] = {
            "underlying": vs.underlying,
            "base_date": jsonable(vs.base_date),
            "expiries": jsonable(list(vs.expiries)),
            "t": jsonable(vs.t),
            "forwards": jsonable(vs.forwards),
            "points": points,
            "arbitrage": to_records(vs.arbitrage()),
        }
        if body.grid is not None:
            k = np.asarray(body.grid.k, dtype=float)[None, :]
            t = np.asarray(body.grid.t, dtype=float)[:, None]
            out["grid"] = jsonable({"k": body.grid.k, "t": body.grid.t})
            out["vols"] = jsonable(np.asarray(vs.vol(k, t)))
        return out

    @app.post("/v1/leadlag")
    def leadlag(body: LeadLagBody) -> dict[str, Any]:
        run = services.leadlag_run(cfg, body.x, body.y, max_lag=body.max_lag, depth=body.depth)
        return {
            "assets": run.assets,
            "n": run.n,
            "ccf": jsonable(asdict(run.ccf)),
            "hy": jsonable(asdict(run.hy)),
            "granger": jsonable(asdict(run.granger)) if run.granger is not None else None,
        }

    @app.post("/v1/cointegration")
    def cointegration(body: CointBody) -> dict[str, Any]:
        run = services.coint_run(cfg, body.assets, det_order=body.det_order, k_ar_diff=body.k_ar_diff,
                                 bootstrap=body.bootstrap, seed=body.seed, hedge=body.hedge, depth=body.depth,
                                 device=body.device)  # fmt: skip
        jo, ratio = run.johansen, run.hedge
        johansen: dict[str, Any] = {k: v for k, v in asdict(jo).items() if k not in {"beta", "alpha"}}
        johansen["beta"] = to_records(jo.beta.reset_index(names="asset"))
        johansen["alpha"] = to_records(jo.alpha.reset_index(names="asset"))
        hedge: dict[str, Any] = {
            k: v for k, v in asdict(ratio).items() if k != "spread"
        }  # statistics only, never the series
        hedge["beta"], hedge["se"] = ratio.beta.to_dict(), ratio.se.to_dict()  # keyed by asset
        eg = {k: v for k, v in asdict(run.eg).items() if k != "residual"} if run.eg is not None else None
        return {
            "assets": run.assets,
            "n": run.n,
            "johansen": jsonable(johansen),
            "hedge": jsonable(hedge),
            "eg": jsonable(eg),
            "po": jsonable(asdict(run.po)) if run.po is not None else None,
        }

    @app.post("/v1/unitroot")
    def unitroot(body: UnitRootBody) -> dict[str, Any]:
        run = services.unitroot_run(cfg, body.asset, on=body.on, trend=body.trend, depth=body.depth)
        return {
            "asset": run.asset,
            "on": run.on,
            "n": run.n,
            "verdict": run.verdict,
            "tests": to_records(run.table.reset_index(names="test")),
        }

    @app.post("/v1/deseasonalize")
    def deseasonalize(body: DeseasonBody) -> dict[str, Any]:
        run = services.deseason_run(cfg, body.asset, method=body.method, harmonics=body.harmonics, depth=body.depth)
        return {  # the monthly seasonal and statistics only, never the adjusted series
            "asset": run.asset,
            "method": run.method,
            "n": run.n,
            "by_month": to_records(run.by_month),
            "amplitude": jsonable(run.amplitude),
            "harmonics": run.harmonics,
            "r2": jsonable(run.r2),
            "tests": to_records(run.tests.reset_index(names="test")),
            "verdict": run.verdict,
        }

    @app.post("/v1/curve-seasonality")
    def curve_seasonality(body: CurveSeasonBody) -> dict[str, Any]:
        run = services.curve_season_run(cfg, body.root, basis=body.basis, harmonics=body.harmonics, model=body.model,
                                        max_tau=body.max_tau)  # fmt: skip
        return {  # the premium by delivery month and statistics only, never prices
            "root": run.root,
            "model": run.model,
            "basis": run.basis,
            "premium": to_records(run.premium),
            "dates_used": run.dates_used,
            "dates_skipped": run.dates_skipped,
            "params": jsonable(run.params),
            "loglike": jsonable(run.loglike),
        }

    @app.post("/v1/risk/tail")
    def risk_tail(body: TailRiskBody) -> dict[str, Any]:
        run = services.tail_risk_run(cfg, body.roots, body.weights, methods=body.method, level=body.level,
                                     horizon=body.horizon, window=body.window, sims=body.sims, seed=body.seed,
                                     backtest=body.backtest, dist=body.dist)  # fmt: skip
        return {
            "as_of": jsonable(run.as_of),
            "weights": run.weights,
            "n_returns": run.n_returns,
            "results": [jsonable(asdict(r)) for r in run.results],
            "backtests": jsonable(run.backtests),
        }

    @app.post("/v1/risk")
    def risk(body: RiskBody) -> dict[str, Any]:
        run = services.risk_run(cfg, _rows(body.portfolio, ("vol", "rate")), methods=body.method, level=body.level,
                                horizon=body.horizon, window=body.window, paths=body.paths, seed=body.seed,
                                as_of=body.as_of, device=body.device)  # fmt: skip
        return {
            "as_of": jsonable(run.as_of),
            "currency": run.book.currency if run.book is not None else None,
            "results": [jsonable(asdict(r)) for r in run.results],
        }


@configured("serve")
def serve(port: int = 8765, settings: Settings | None = None) -> None:
    """Serve :func:`create_app` on ``127.0.0.1:port`` until interrupted.

    Args:
        port: TCP port.
        settings: Configuration.
    """
    uvicorn.run(create_app(settings), host=HOST, port=port, log_level="info")
