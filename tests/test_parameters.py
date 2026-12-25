"""Parameters of ``config.toml``: precedence, checks, and that every section reaches the code."""

from __future__ import annotations

import inspect
import re
import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from commodities_quant import ConfigError, api, cli, services
from commodities_quant.config import Settings, load_settings
from commodities_quant.model_services import WindowRule
from commodities_quant.option_models import STYLES, TREE_STEPS, resolve_model
from commodities_quant.parameters import UNSET, builtin_parameters, configured, load_parameters, parameters_table
from commodities_quant.signals.trend import DEFAULT_SPEEDS
from commodities_quant.validation import VERDICT_LIMITS
from tests.conftest import seasonal_history

runner = CliRunner()


def _settings(tmp_path, text: str) -> Settings:
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    return load_settings(tmp_path / "config.toml")


def test_the_file_overrides_the_package_key_by_key(tmp_path) -> None:
    got = _settings(tmp_path, "[parameters.databento]\nmax_usd = 2\n").parameters["databento"]
    assert got["max_usd"] == 2.0
    assert isinstance(got["max_usd"], float)
    assert got["days"] == builtin_parameters()["databento"]["days"]
    assert _settings(tmp_path, "").parameters == builtin_parameters()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[parameters.moon]\nx = 1\n", "unknown section"),
        ("[parameters.databento]\nmax_uds = 1\n", "unknown key parameters.databento.max_uds"),
        ('[parameters.databento]\nmax_usd = "5"\n', "must be a number"),
        ("[parameters.databento]\nmax_usd = true\n", "must be a number"),
        ("[parameters.databento]\nmax_usd = inf\n", "finite"),
        ("[parameters.databento]\ndays = 1.5\n", "of type int"),
        ("[parameters.regime]\nfit_rows = 300.5\n", "an integer"),
        ('[parameters.sweep]\nskips = ["a"]\n', "list of int"),
        ("[parameters.sweep]\nskips = []\n", "list of int"),
        ("[parameters.backtest]\nflip = 1\n", "of type bool"),
        ("[parameters]\nmax_usd = 1\n", "must be a table"),
    ],
)
def test_a_wrong_file_is_refused(tmp_path, text, message) -> None:
    with pytest.raises(ConfigError, match=message):
        _settings(tmp_path, text)


def test_an_argument_wins_and_none_means_not_given(tmp_path) -> None:
    @configured("databento")
    def shown(settings: Settings, days: int = 1, other: str = "kept") -> tuple[int, str]:
        assert settings is not None
        return days, other

    settings = _settings(tmp_path, "[parameters.databento]\ndays = 9\n")
    assert shown(settings) == (9, "kept")
    assert shown(settings, None) == (9, "kept")
    assert shown(settings, days=3) == (3, "kept")
    assert shown(settings, 0) == (0, "kept")


def test_load_parameters_does_not_change_the_defaults() -> None:
    before = builtin_parameters()["databento"]["max_usd"]
    assert load_parameters({"databento": {"max_usd": 1.0}})["databento"]["max_usd"] == 1.0
    assert builtin_parameters()["databento"]["max_usd"] == before


# --- the file and the code agree --------------------------------------------------------------------------------------

#: Arguments with a default that are not parameters: the question itself, data handed in, or the configured device.
_NOT_PARAMETERS = {"start", "end", "frame", "client", "today", "provider", "dry_run", "as_of", "weights", "device", "date",
                   "backfilled", "when", "columns", "roots", "lookback", "settings", "options"}  # fmt: skip


def _services() -> dict[str, tuple[str, Callable[..., Any]]]:
    out = {}
    for name, function in vars(services).items():
        inner = getattr(function, "__wrapped__", None)
        if inspect.isfunction(function) and inner is not None and not hasattr(inner, "cache_info"):
            source = inspect.getclosurevars(function).nonlocals
            out[name] = (source["section"], inner)
    return out


def test_every_default_of_a_service_is_in_the_file() -> None:
    found = _services()
    assert len(found) > 18
    for name, (section, function) in found.items():
        keys = builtin_parameters()[section]
        for key, parameter in inspect.signature(function).parameters.items():
            if parameter.default is inspect.Parameter.empty or key in _NOT_PARAMETERS:
                continue
            assert key in keys, f"{name}: {key} has a default that parameters.toml does not list"
            default = parameter.default
            if isinstance(default, tuple):
                default = list(default)
            empty = [] if isinstance(keys[key], list) else UNSET
            assert keys[key] == (default if default is not None else empty), f"{name}: {key}"


def test_no_service_has_defaults_outside_the_file() -> None:
    known = set(_services())
    for name, function in vars(services).items():
        if not inspect.isfunction(function) or name.startswith("_") or name in known:
            continue
        signature = inspect.signature(function).parameters
        if "settings" in signature:
            loose = {k for k, p in signature.items() if p.default is not inspect.Parameter.empty}
            assert loose <= {*_NOT_PARAMETERS, "depth", "kind"}, f"{name}: {loose}"  # shared loaders: callers pass them


def test_the_other_sections_match_the_code() -> None:
    given = builtin_parameters()
    assert tuple(zip(given["trend"]["fast"], given["trend"]["slow"], strict=True)) == DEFAULT_SPEEDS
    rule = WindowRule()
    assert dict(given["model_window"]) == {
        "full": rule.full, "full_history": rule.full_history, "minimum": rule.minimum,
        "lookbacks": list(rule.lookbacks), "short_lookbacks": list(rule.short_lookbacks),
    }  # fmt: skip
    assert tuple(given["validate"][k] for k in ("dsr_min", "pbo_max", "spa_max")) == VERDICT_LIMITS
    assert set(given["lookback"]) == set(services.SIGNALS)
    own = given["price_option"]
    assert {"european": own["european_model"], "american": own["american_model"]} == STYLES
    assert (own["steps"], own["default_style"]) == (TREE_STEPS, resolve_model()[1])


def test_the_example_file_lists_every_parameter() -> None:
    text = (Path(__file__).parents[1] / "config.example.toml").read_text(encoding="utf-8")
    block = text[text.index("# --- Parameters:") :]
    lines = [line[2:] for line in block.splitlines() if re.match(r"# (\[parameters\.|[a-z_]+ = )", line)]
    assert tomllib.loads("\n".join(lines))["parameters"] == {k: dict(v) for k, v in builtin_parameters().items()}


# --- the configuration reaches the SDK, the commands and the API --------------------------------------------------------

_FILE = """data_dir = "data"
[parameters.backtest]
target = 0.2
max_gross = 3.0
[parameters.lookback]
momentum = 60
[parameters.sweep]
lookbacks = [40, 80]
skips = [5]
[parameters.regime]
fit_rows = 260
[parameters.weather]
rows = 3
[parameters.trend]
fast = [4]
slow = [16]
[parameters.continuous]
depth = 2
"""


@pytest.fixture
def stored(tmp_path) -> Settings:
    settings = _settings(tmp_path, _FILE)
    path = settings.history_path("ZS")
    from commodities_quant.storage import save_history

    assert save_history(seasonal_history(settings.spec("ZS"), years=2), path)
    return settings


def test_services_use_the_file_and_an_argument_wins(stored) -> None:
    got = services.backtest_run(stored, "momentum", ["ZS"])
    same = services.backtest_run(stored, "momentum", ["ZS"], lookback=60, target=0.2, max_gross=3.0)
    other = services.backtest_run(stored, "momentum", ["ZS"], lookback=60, target=0.1, max_gross=3.0)
    assert got.result is not None
    assert same.result is not None
    assert other.result is not None
    assert got.result.frame.equals(same.result.frame)
    assert not got.result.frame.equals(other.result.frame)
    assert services.regime_run(stored, "ZS").fit_rows == 260
    assert set(services.sweep_run(stored, ["ZS"]).table["lookback"]) == {40, 80}
    trend = services.backtest_run(stored, "trend", ["ZS"]).result
    usual = replace(stored, parameters={**stored.parameters, "trend": builtin_parameters()["trend"]})
    plain = services.backtest_run(usual, "trend", ["ZS"]).result
    assert trend is not None
    assert plain is not None
    assert not trend.frame.equals(plain.frame)


def test_the_trend_speeds_need_pairs(stored, tmp_path) -> None:
    broken = _settings(tmp_path, _FILE.replace("slow = [16]", "slow = [16, 32]"))
    with pytest.raises(ConfigError, match="same length"):
        services.backtest_run(broken, "trend", ["ZS"])


def test_commands_use_the_file(stored) -> None:
    cfg = ["--config", str(stored.source)]
    swept = runner.invoke(cli.app, ["sweep", "momentum", "ZS", *cfg])
    assert swept.exit_code == 0, swept.output
    assert "2 combination(s)" in swept.output
    one = runner.invoke(cli.app, ["sweep", "momentum", "ZS", "--lookbacks", "40", f"--config={stored.source}"])
    assert "1 combination(s)" in one.output
    regime = runner.invoke(cli.app, ["regime", "ZS", *cfg])
    assert "first 260 rows" in regime.output
    helped = runner.invoke(cli.app, ["backtest", "--help"], env={"COMMODITIES_QUANT_CONFIG": str(stored.source)})
    assert helped.exit_code == 0


def test_a_wrong_file_stops_every_command_with_one_line(tmp_path) -> None:
    (tmp_path / "bad.toml").write_text("[parameters.backtest]\ntarget = 'x'\n", encoding="utf-8")
    got = runner.invoke(cli.app, ["backtest", "momentum", "ZS", "--config", str(tmp_path / "bad.toml")])
    assert got.exit_code == 2
    assert "parameters.backtest.target" in re.sub(r"\s+", " ", got.output)


def test_the_parameters_command(stored) -> None:
    got = runner.invoke(cli.app, ["parameters", "backtest", "--config", str(stored.source)])
    assert got.exit_code == 0, got.output
    line = next(row for row in got.output.splitlines() if "target" in row)
    assert "0.2" in line
    assert "config.toml" in line
    assert runner.invoke(cli.app, ["parameters", "moon"]).exit_code == 2
    table = parameters_table(stored.parameters)
    assert set(table["section"]) == set(builtin_parameters())
    assert (table["origin"] == "config.toml").sum() == 10


def test_two_applications_keep_their_own_parameters(stored, tmp_path) -> None:
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    plain = _settings(plain_dir, f"data_dir = '{stored.data_dir.as_posix()}'\n")
    mine, theirs = TestClient(api.create_app(stored)), TestClient(api.create_app(plain))
    body = {"asset": "ZS"}
    assert mine.post("/v1/regime", json=body).json()["fit_rows"] == 260
    assert theirs.post("/v1/regime", json=body).json()["fit_rows"] != 260
    assert mine.post("/v1/regime", json={**body, "fit_rows": 300}).json()["fit_rows"] == 300
    assert mine.get("/v1/continuous/ZS").json()["depth"] == 2
    assert mine.get("/v1/continuous/ZS?depth=1").json()["depth"] == 1
    assert theirs.get("/v1/continuous/ZS").json()["depth"] == 1
    assert len(mine.post("/v1/sweep", json={"assets": ["ZS"]}).json()["rows"]) == 2


def test_a_configured_value_above_an_api_limit_is_a_422(tmp_path, stored) -> None:
    big = _settings(tmp_path, _FILE + "[parameters.risk]\npaths = 999999999\n")
    got = TestClient(api.create_app(big)).post("/v1/risk", json={"portfolio": [
        {"underlying": "ZS", "kind": "F", "quantity": 1, "forward": 1000.0}]})  # fmt: skip
    assert got.status_code == 422
    assert "paths" in got.json()["detail"]


def test_the_table_keeps_whole_numbers_whole() -> None:
    table = parameters_table(builtin_parameters(), "databento").set_index("key")
    assert repr(table.loc["days", "value"]) == "400"
