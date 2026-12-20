"""Tests for config.toml loading (Settings)."""

from __future__ import annotations

from pathlib import Path

import pytest

from commodities_quant import ConfigError, ContractError
from commodities_quant.backend import DEVICE_ENV
from commodities_quant.config import CONFIG_ENV, HOME_ENV, Settings, load_settings

ZR = """
[instruments.ZR]
name = "Rough rice"
exchange = "CBOT"
calendar = "us"
months = "FHKNUX"
unit = "US$/cwt"
expiry = { rule = "business_days_before", day = 15, n = 1 }
symbols = { yahoo = "{root}{month}{yy}.CBT" }
providers = ["yahoo"]
"""


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in (CONFIG_ENV, HOME_ENV, DEVICE_ENV):
        monkeypatch.delenv(name, raising=False)
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_without_file(clean_env):
    settings = load_settings()
    assert settings.source is None
    assert settings.data_dir == (clean_env / "data").resolve()
    assert settings.device == "auto"
    assert settings.provider_options == {}
    assert settings.spec("zs").providers == ("yahoo", "b3_mirror")
    assert {"ZS", "SJC", "SOY", "CL"} <= set(settings.instruments)


def test_home_env_sets_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv(HOME_ENV, str(tmp_path / "home"))
    assert load_settings().data_dir == (tmp_path / "home" / "data").resolve()


def test_cwd_file_is_used(clean_env):
    cfg = _write(clean_env / "config.toml", 'device = "cpu"\n')
    settings = load_settings()
    assert settings.source == cfg.resolve()
    assert settings.device == "cpu"


def test_env_path_beats_cwd_file(monkeypatch, clean_env, tmp_path):
    _write(clean_env / "config.toml", 'device = "cpu"\n')
    other = _write(tmp_path / "other" / "c.toml", 'device = "gpu"\n')
    monkeypatch.setenv(CONFIG_ENV, str(other))
    assert load_settings().device == "gpu"


def test_argument_beats_env(monkeypatch, tmp_path):
    env_file = _write(tmp_path / "env.toml", 'device = "gpu"\n')
    arg_file = _write(tmp_path / "arg.toml", 'device = "cpu"\n')
    monkeypatch.setenv(CONFIG_ENV, str(env_file))
    assert load_settings(arg_file).device == "cpu"


def test_device_env_overrides_file(monkeypatch, tmp_path):
    cfg = _write(tmp_path / "c.toml", 'device = "cpu"\n')
    monkeypatch.setenv(DEVICE_ENV, "gpu")
    assert load_settings(cfg).device == "gpu"


def test_instrument_override_and_addition(tmp_path):
    cfg = _write(tmp_path / "c.toml", '[instruments.ZS]\nproviders = ["yahoo", "b3_mirror", "csv"]\n' + ZR)
    settings = load_settings(cfg)
    assert settings.spec("ZS").providers == ("yahoo", "b3_mirror", "csv")
    assert settings.spec("ZS").months == (1, 3, 5, 7, 8, 9, 11)
    assert settings.spec("zr").months == (1, 3, 5, 7, 9, 11)


def test_provider_options(tmp_path):
    cfg = _write(tmp_path / "c.toml", '[providers.yahoo]\ntimeout = 5.0\n[providers.csv]\npath = "drop.csv"\n')
    settings = load_settings(cfg)
    assert settings.provider_options["yahoo"] == {"timeout": 5.0}
    assert settings.provider_options["csv"] == {"path": str((tmp_path / "drop.csv").resolve())}


def test_relative_provider_paths_resolve_next_to_config(tmp_path, monkeypatch):  # final review, Focus 3 class
    cfg = _write(
        tmp_path / "cfgdir" / "config.toml",
        '[providers.csv]\npath = "data/drop/curves.csv"\n[providers.other]\ncache_dir = "cache"\nlabel = "x"\n',
    )
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    settings = load_settings(cfg)
    assert settings.provider_options["csv"]["path"] == str(
        (tmp_path / "cfgdir" / "data" / "drop" / "curves.csv").resolve()
    )
    assert settings.provider_options["other"]["cache_dir"] == str((tmp_path / "cfgdir" / "cache").resolve())
    assert settings.provider_options["other"]["label"] == "x"  # not path-like: untouched


def test_relative_data_dir_resolves_next_to_config(tmp_path, monkeypatch):  # Review Focus 3
    cfg = _write(tmp_path / "a" / "config.toml", 'data_dir = "data"\n')
    elsewhere = tmp_path / "b"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert load_settings(cfg).data_dir == (tmp_path / "a" / "data").resolve()


def test_absolute_data_dir_is_kept(tmp_path):
    target = tmp_path / "store"
    cfg = _write(tmp_path / "c.toml", f"data_dir = '{target.as_posix()}'\n")
    assert load_settings(cfg).data_dir == target.resolve()


def test_history_and_backfill_paths(tmp_path):
    settings = load_settings(_write(tmp_path / "c.toml", 'data_dir = "d"\n'))
    base = (tmp_path / "d").resolve()
    assert settings.history_path("zs") == base / "curves" / "zs_curve_history.parquet"
    assert settings.backfill_path("ZS") == base / "backfill" / "zs_backfilled.parquet"
    assert settings.history_path("SB") != settings.backfill_path("ZS")


def test_unknown_root_raises_contract_error():
    with pytest.raises(ContractError, match="unknown root"):
        load_settings().spec("XX")


def test_settings_is_frozen():
    settings: Settings = load_settings()
    with pytest.raises(AttributeError):
        settings.device = "cpu"  # type: ignore[misc]


def test_missing_explicit_path_raises(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.toml")


def test_missing_env_path_raises(monkeypatch, tmp_path):
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path / "nope.toml"))
    with pytest.raises(ConfigError, match=CONFIG_ENV):
        load_settings()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("device = ", "TOML"),
        ('colour = "red"\n', "unknown key"),
        ('device = "tpu"\n', "device"),
        ("data_dir = 3\n", "data_dir"),
        ('providers = "yahoo"\n', "providers"),
        ("[providers]\nyahoo = 3\n", "providers.yahoo"),
        ('instruments = "ZS"\n', "instruments"),
        ('[instruments.ZS]\nmonths = "FA"\n', "month"),
        ('[instruments.ZZ]\nunit = "x"\n', "missing"),
    ],
)
def test_invalid_file_raises(tmp_path, text, match):
    cfg = _write(tmp_path / "c.toml", text)
    with pytest.raises(ConfigError, match=match):
        load_settings(cfg)


def test_options_path(tmp_path):
    settings = load_settings(_write(tmp_path / "c.toml", 'data_dir = "d"\n'))
    assert settings.options_path("chain") == (tmp_path / "d" / "options" / "chain_iv.parquet").resolve()


@pytest.mark.parametrize("root", ["../zs", "a/b", "a\\b", "", "z s", "C:zs"])
def test_root_paths_reject_non_identifiers(tmp_path, root) -> None:
    from commodities_quant import ContractError

    settings = load_settings(_write(tmp_path / "config.toml", 'data_dir = "data"\n'))
    with pytest.raises(ContractError):
        settings.history_path(root)
    with pytest.raises(ContractError):
        settings.backfill_path(root)
    assert settings.history_path(" zs ").name == "zs_curve_history.parquet"
