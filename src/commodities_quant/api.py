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
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd

from commodities_quant import __version__
from commodities_quant.backend import array_module
from commodities_quant.config import Settings, load_settings
from commodities_quant.errors import (
    BackendError,
    CommoditiesQuantError,
    ConfigError,
    ContractError,
    DataNotFoundError,
    DependencyError,
)

try:
    import uvicorn
    from fastapi import FastAPI, Query, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from starlette.exceptions import HTTPException as StarletteHTTPException
except ImportError as exc:  # pragma: no cover - exercised by a test that hides fastapi
    raise DependencyError("the HTTP API needs the api extra: pip install 'commodities-quant[api]'") from exc

logger = logging.getLogger(__name__)

Day = Annotated[dt.date | None, Query(description="ISO date, e.g. 2026-12-08.")]
Depth = Annotated[int, Query(ge=1, description="Roll-cycle depth: 1 = front.")]
Bucket = Literal["month", "week", "dayofyear"]

HOST = "127.0.0.1"
DEFAULT_PORT = 8765

#: Exception type -> HTTP status, most specific first.
STATUS: tuple[tuple[type[Exception], int], ...] = (
    (DataNotFoundError, 404),
    (DependencyError, 501),
    (ConfigError, 400),  # includes UnitError
    (ContractError, 400),
    (BackendError, 400),
)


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
    if isinstance(value, (pd.Series, pd.Index, np.ndarray, list, tuple)):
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

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        try:
            device = "gpu" if array_module(cfg.device).__name__ == "cupy" else "cpu"
        except BackendError:
            device = "cpu"
        return {"status": "ok", "version": __version__, "device": device}

    @app.get("/v1/instruments")
    def instruments() -> dict[str, Any]:
        return {"instruments": to_records(services.instruments_table(cfg))}

    @app.get("/v1/spreads")
    def spreads() -> dict[str, Any]:
        return {"spreads": to_records(services.spreads_table(cfg))}

    @app.get("/v1/history/{root}")
    def history(root: str, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spec(root)
        rows = services.history(cfg, spec.root, start=start, end=end)
        return {"root": spec.root, "unit": spec.unit, "currency": spec.currency, "rows": to_records(rows)}

    @app.get("/v1/curves/{root}")
    def curves(root: str, date: Day = None, backfilled: bool = False) -> dict[str, Any]:
        view = services.curve(cfg, root, date=date, backfilled=backfilled)
        return {
            "root": view.root,
            "base_date": jsonable(view.base_date),
            "unit": view.unit,
            "currency": view.currency,
            "rows": to_records(view.rows),
        }

    @app.get("/v1/continuous/{root}")
    def continuous(root: str, depth: Depth = 1, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spec(root)
        rows = services.continuous(cfg, spec.root, depth=depth, start=start, end=end)
        return {"root": spec.root, "unit": spec.unit, "depth": depth, "rows": to_records(rows)}

    @app.get("/v1/carry/{root}")
    def carry(root: str, near: Depth = 1, far: Depth = 2, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spec(root)
        rows = services.carry(cfg, spec.root, near=near, far=far, start=start, end=end)
        return {"root": spec.root, "unit": "annualised fraction", "rows": to_records(rows)}

    @app.get("/v1/spreads/{name}/series")
    def spread_series(name: str, depth: Depth = 1, start: Day = None, end: Day = None) -> dict[str, Any]:
        spec = cfg.spread(name)
        rows = services.spread(cfg, spec.name, depth=depth, start=start, end=end)
        return {"name": spec.name, "unit": spec.unit, "depth": depth, "rows": to_records(rows)}

    @app.get("/v1/seasonal/{target}")
    def seasonal(target: str, by: Bucket = "month", depth: Depth = 1) -> dict[str, Any]:
        view = services.seasonal(cfg, target, by=by, depth=depth)
        name = cfg.spread(target).name if target.strip().lower() in cfg.spreads else cfg.spec(target).root
        return {"target": name, "series": view.label, "unit": view.unit, "by": by,
                "rows": to_records(view.profile.reset_index())}  # fmt: skip

    return app


def serve(port: int = DEFAULT_PORT, settings: Settings | None = None) -> None:
    """Serve :func:`create_app` on ``127.0.0.1:port`` until interrupted.

    Args:
        port: TCP port.
        settings: Configuration.
    """
    uvicorn.run(create_app(settings), host=HOST, port=port, log_level="info")
