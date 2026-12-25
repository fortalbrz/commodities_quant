"""The ``price-option`` command: every model, implied vol, and its exit codes."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from commodities_quant.cli import app
from commodities_quant.option_models import american_implied_vol, bachelier_price, baw_price, bjs_price
from commodities_quant.options import black76_greeks, black76_price

runner = CliRunner()
BASE = ["price-option", "--forward", "1400", "--strike", "1450", "--years", "0.5", "--rate", "0.04"]


def _values(output: str) -> dict[str, str]:
    """The Markdown table of the command: name -> value."""
    rows = [[c.strip() for c in line.strip("| \n").split("|")] for line in output.splitlines() if line.startswith("|")]
    return {row[0]: row[1] for row in rows if len(row) == 2}


def test_black76_by_default_with_greeks() -> None:
    result = runner.invoke(app, [*BASE, "--vol", "0.2"])
    assert result.exit_code == 0, result.output
    out = _values(result.output)
    assert float(out["price"]) == pytest.approx(float(black76_price(1400, 1450, 0.5, 0.2, 0.04)), rel=1e-5)
    greeks = black76_greeks(1400, 1450, 0.5, 0.2, 0.04)
    for name, value in greeks.items():
        assert float(out[name]) == pytest.approx(float(value), rel=1e-4), name
    assert out["model"] == "black76 (european)"
    assert "Call 1450 on a future at 1400" in result.output


@pytest.mark.parametrize(("model", "price"), [("baw", baw_price), ("bjs", bjs_price)])
def test_american_puts(model, price) -> None:
    result = runner.invoke(app, [*BASE, "--vol", "0.2", "--put", "--model", model])
    assert result.exit_code == 0, result.output
    out = _values(result.output)
    assert float(out["price"]) == pytest.approx(price(1400, 1450, 0.5, 0.2, 0.04, False), rel=1e-5)
    assert out["model"] == f"{model} (american)"


def test_style_and_tree() -> None:
    american = runner.invoke(app, [*BASE, "--vol", "0.2", "--style", "american"])
    assert _values(american.output)["model"] == "baw (american)"
    tree = runner.invoke(app, [*BASE, "--vol", "0.2", "--model", "tree", "--steps", "100"])
    assert tree.exit_code == 0, tree.output
    assert _values(tree.output)["model"] == "tree (american)"


def test_bachelier_takes_a_negative_forward() -> None:
    args = [
        "price-option",
        "--forward",
        "-5",
        "--strike",
        "-8",
        "--years",
        "0.25",
        "--vol",
        "12",
        "--model",
        "bachelier",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert float(_values(result.output)["price"]) == pytest.approx(bachelier_price(-5, -8, 0.25, 12), rel=1e-5)


def test_price_gives_the_implied_vol() -> None:
    premium = baw_price(1400, 1450, 0.5, 0.23, 0.04, False)
    result = runner.invoke(app, [*BASE, "--price", repr(premium), "--put", "--model", "baw"])
    assert result.exit_code == 0, result.output
    out = _values(result.output)
    assert float(out["implied vol"]) == pytest.approx(0.23, rel=1e-5)
    assert float(out["implied vol"]) == pytest.approx(
        american_implied_vol(premium, 1400, 1450, 0.5, 0.04, False), rel=1e-5
    )
    assert float(out["price"]) == pytest.approx(premium, rel=1e-5)
    assert float(out["delta"]) < 0


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ([], "give --vol or --price"),
        (["--vol", "0.2", "--price", "50"], "give --vol or --price, not both"),
        (["--vol", "0.2", "--model", "heston"], "model must be one of"),
        (["--vol", "0.2", "--model", "black76", "--style", "american"], "black76 prices european options"),
        (["--price", "50", "--model", "black76", "--style", "american"], "black76 prices european options"),
        (["--vol", "0.2", "--style", "asian"], "style must be"),
        (["--vol", "0.2", "--model", "tree", "--steps", "2"], "steps"),
    ],
)
def test_bad_arguments_exit_2(extra, message) -> None:
    result = runner.invoke(app, [*BASE, *extra])
    assert result.exit_code == 2
    assert message in result.output


def test_negative_vol_or_years_exit_2() -> None:
    assert runner.invoke(app, [*BASE, "--vol", "-0.2"]).exit_code == 2
    assert runner.invoke(app, [*BASE[:5], "--years", "-1", "--vol", "0.2"]).exit_code == 2


def test_no_result_exits_1_with_the_reason() -> None:
    result = runner.invoke(app, [*BASE, "--price", "10", "--put", "--model", "baw"])  # intrinsic value is 50
    assert result.exit_code == 1
    assert "no implied vol" in result.output
    args = ["price-option", "--forward", "-5", "--strike", "10", "--years", "0.25", "--vol", "0.3"]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "bachelier" in result.output


FILE = """[parameters.price_option]
rate = 0.04
default_style = "american"
american_model = "bjs"
european_model = "bachelier"
"""


@pytest.mark.parametrize(
    ("asked", "model"),
    [
        ([], "bjs (american)"),
        (["--style", "european"], "bachelier (european)"),
        (["--style", "american"], "bjs (american)"),
        (["--model", "black76"], "black76 (european)"),
        (["--model", "baw"], "baw (american)"),
    ],
)
def test_the_configuration_chooses_what_is_not_asked(tmp_path, asked, model) -> None:
    path = tmp_path / "config.toml"
    path.write_text(FILE, encoding="utf-8")
    result = runner.invoke(app, [*BASE[:-2], "--vol", "0.2", "--config", str(path), *asked])
    assert result.exit_code == 0, result.output
    assert _values(result.output)["model"] == model
    assert "rate 0.04" in result.output


def test_a_model_of_the_wrong_style_in_the_file_is_refused(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('[parameters.price_option]\neuropean_model = "baw"\n', encoding="utf-8")
    result = runner.invoke(app, [*BASE, "--vol", "0.2", "--config", str(path)])
    assert result.exit_code == 2
    assert "baw prices american options" in result.output
