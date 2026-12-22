"""The baseline run must reproduce the figures reported in the manuscript."""

from pathlib import Path

import pandas as pd
import pytest

from adr_research import pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "adr_prices_daily.csv"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("baseline")
    summary = pipeline.run_pipeline(DATA, out)
    tables = {path.stem: pd.read_csv(path) for path in (out / "tables").glob("*.csv")}
    return summary, tables, out


def test_sample(run):
    summary, _, _ = run
    # one session is lost when the USD/COP quote is aligned with the NYSE close
    assert summary["fx_lead"] == 1
    assert summary["sample"] == {"price_rows": 2509, "return_rows": 2508, "start_date": "2016-02-01", "end_date": "2026-01-26",
                                 "file_price_rows": 2510, "file_end_date": "2026-01-27"}
    assert summary["stationary_series"] == ["EC", "AVAL", "CIB", "SP500", "USD_COP"]


def test_selected_models_and_breaks(run):
    summary, _, _ = run
    assert summary["best_models"] == {"AVAL": "EGARCH", "CIB": "GARCH", "EC": "GARCH"}
    assert summary["ec_break_dates"] == ["2017-08-11", "2019-04-30", "2021-06-08", "2022-02-01", "2022-10-12"]


# ADR, model, BIC, S&P 500 beta, USD/COP gamma, alpha1, beta1, nu, ARCH-LM p
MANUSCRIPT = [
    ("EC", "GARCH", 10668.75, 0.8685, -0.4601, 0.0647, 0.9104, 6.2858, 0.0167),
    ("AVAL", "EGARCH", 9669.85, 0.5254, -0.3964, 0.2082, 0.9630, 5.3187, 0.3433),
    ("CIB", "GARCH", 9799.49, 0.7083, -0.4376, 0.1512, 0.6930, 4.8658, 0.5306),
]


def test_same_day_quote_reproduces_first_submission(tmp_path):
    """With no alignment the pipeline returns the figures of the first submitted version."""
    summary = pipeline.run_pipeline(DATA, tmp_path, fx_lead=0)
    best = pd.read_csv(tmp_path / "tables" / "best_models.csv").set_index("ADR")
    assert summary["sample"]["return_rows"] == 2509
    assert best.loc["EC", "USD_COP_gamma"] == pytest.approx(-0.0547, abs=5e-4)
    assert best.loc["AVAL", "USD_COP_gamma"] == pytest.approx(-0.1127, abs=5e-4)
    assert best.loc["CIB", "USD_COP_gamma"] == pytest.approx(-0.0880, abs=5e-4)


def test_exchange_rate_timing(run):
    """The USD/COP quote dated t+1 is the one that moves with the NYSE close of t."""
    _, tables, _ = run
    timing = tables["fx_timing"].set_index("series")
    assert timing.loc["SP500", "usd_cop_dated_t+0"] == pytest.approx(-0.003, abs=2e-3)
    assert timing.loc["SP500", "usd_cop_dated_t+1"] == pytest.approx(-0.245, abs=2e-3)
    for adr in ("EC", "AVAL", "CIB"):
        assert abs(timing.loc[adr, "usd_cop_dated_t+1"]) > 4 * abs(timing.loc[adr, "usd_cop_dated_t+0"])


@pytest.mark.parametrize("adr, model, bic, beta, gamma, alpha1, beta1, nu, arch_lm", MANUSCRIPT)
def test_selected_model_estimates(run, adr, model, bic, beta, gamma, alpha1, beta1, nu, arch_lm):
    _, tables, _ = run
    row = tables["best_models"].set_index("ADR").loc[adr]
    assert row["Model"] == model
    assert row["BIC"] == pytest.approx(bic, abs=0.01)
    assert row["SP500_beta"] == pytest.approx(beta, abs=5e-4)
    assert row["USD_COP_gamma"] == pytest.approx(gamma, abs=5e-4)
    assert row["alpha1"] == pytest.approx(alpha1, abs=5e-4)
    assert row["beta1"] == pytest.approx(beta1, abs=5e-4)
    assert row["nu"] == pytest.approx(nu, abs=5e-4)
    assert row["ARCH_LM_p"] == pytest.approx(arch_lm, abs=5e-4)


def test_gjr_persistence_includes_half_gamma(run):
    _, tables, _ = run
    gjr = tables["garch_model_comparison"].query("Model == 'GJR'")
    expected = gjr["alpha1"] + gjr["beta1"] + gjr["asym_gamma1"] / 2
    assert (gjr["persistence"] - expected).abs().max() < 1e-12


def test_terminal_marker_is_not_reported_as_break(run):
    summary, tables, _ = run
    breaks = tables["ec_breaks"]
    assert breaks["is_terminal_marker"].sum() == 1
    assert "2026-01-26" not in summary["ec_break_dates"]


def test_figures_written(run):
    _, _, out = run
    names = {path.name for path in (out / "figures").glob("*.png")}
    assert names == {"price_levels.png", "conditional_volatility_best_models.png", "rolling_metrics.png", "ec_breaks.png"}
