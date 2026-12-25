"""Parameters of ``config.toml``: precedence, checks, and that every section reaches the code."""

from __future__ import annotations

import pytest

from commodities_quant import ConfigError
from commodities_quant.config import Settings, load_settings
from commodities_quant.parameters import builtin_parameters, configured, load_parameters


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
