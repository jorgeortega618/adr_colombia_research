from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import update_data
from adr_research import pipeline, robustness

ROOT = Path(__file__).resolve().parents[1]
HEADER = "Date;EC;AVAL;CIB;^GSPC;COP=X\n"


def write(tmp_path, body):
    path = tmp_path / "prices.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def test_loader_parses_thousands_separators_and_day_first_dates(tmp_path):
    path = write(tmp_path, "1/02/2016; 2.63 ; 3.72 ; 13.79 ; 1,939.38 ; 3,231.50 \n2/02/2016;2.52;3.52;13.34;1,903.03;3,281.80\n")
    df = pipeline.load_price_data(path)
    assert df["Date"].tolist() == [pd.Timestamp("2016-02-01"), pd.Timestamp("2016-02-02")]
    assert df["^GSPC"].tolist() == [1939.38, 1903.03]


@pytest.mark.parametrize(
    "body, message",
    [
        ("1/02/2016;2.63;;13.79;1939.38;3231.50\n", "missing or non-numeric"),
        ("1/02/2016;2.63;n/a;13.79;1939.38;3231.50\n", "missing or non-numeric"),
        ("1/02/2016;2.63;3.72;13.79;1939.38;3231.50\n1/02/2016;2.6;3.7;13.7;1939.3;3231.5\n", "duplicate date"),
        ("1/02/2016;0;3.72;13.79;1939.38;3231.50\n", "non-positive"),
    ],
)
def test_loader_stops_on_bad_data(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        pipeline.load_price_data(write(tmp_path, body))


def test_loader_rejects_ambiguous_date_format(tmp_path):
    with pytest.raises(ValueError):
        pipeline.load_price_data(write(tmp_path, "2016-02-01;2.63;3.72;13.79;1939.38;3231.50\n"))


def test_weekly_windows_are_converted_to_weeks():
    assert robustness.windows_for_frequency((126, 252, 504), "daily") == [126, 252, 504]
    assert robustness.windows_for_frequency((126, 252, 504), "weekly") == [25, 50, 101]


def test_two_factor_rolling_matches_direct_ols():
    returns = pipeline.compute_log_returns(pipeline.load_price_data(ROOT / "adr_prices_daily.csv"))
    rolling = robustness.rolling_two_factor(returns, [252])
    last = rolling[rolling["ADR"] == "EC"].iloc[-1]
    window = returns.tail(252)
    design = np.column_stack([np.ones(252), window["SP500"], window["USD_COP"]])
    coefficients = np.linalg.lstsq(design, window["EC"].to_numpy(), rcond=None)[0]
    assert last["beta_sp500"] == pytest.approx(coefficients[1], abs=1e-8)
    assert last["gamma_fx"] == pytest.approx(coefficients[2], abs=1e-8)
    assert last["beta_sp500_one_factor"] == pytest.approx(0.8655, abs=5e-4)


def test_break_sensitivity_reproduces_baseline_and_drops_terminal_marker():
    returns = pipeline.compute_log_returns(pipeline.load_price_data(ROOT / "adr_prices_daily.csv"))
    rolling = robustness.rolling_two_factor(returns, [252])
    table = robustness.break_sensitivity(rolling[rolling["ADR"] == "EC"], [10, 15], measures=("beta_sp500_one_factor",))
    by_penalty = table.set_index("penalty")
    assert by_penalty.loc[10, "break_dates"] == "2017-08-11, 2019-04-30, 2021-06-08, 2022-02-01, 2022-10-12"
    assert by_penalty.loc[15, "n_breaks"] == 1


def test_consensus_keeps_breaks_found_under_most_penalties():
    table = pd.DataFrame(
        {
            "ADR": "X", "window": 252, "series": "s", "cost": "l2", "jump": 5,
            "penalty": [5, 10, 20],
            "break_dates": ["2020-03-09, 2021-06-08, 2023-01-10", "2020-03-12, 2021-06-01", "2020-03-10"],
        }
    )
    result = robustness.consensus_breaks(table)
    assert result.loc[0, "consensus_breaks"] == "2020-03-10, 2021-06-08"


def yfinance_like(order):
    dates = pd.date_range("2026-01-22", periods=3, freq="D", name="Date")
    fields = ["Close", "High"]
    tuples = [(f, t) if order == "field_first" else (t, f) for f in fields for t in update_data.TICKERS]
    frame = pd.DataFrame(np.arange(30, dtype=float).reshape(3, 10) + 1, index=dates, columns=pd.MultiIndex.from_tuples(tuples))
    return frame


@pytest.mark.parametrize("order", ["field_first", "ticker_first"])
def test_tidy_download_handles_both_column_layouts(order):
    raw = yfinance_like(order)
    close_ec = ("Close", "EC") if order == "field_first" else ("EC", "Close")
    raw.loc[raw.index[1], close_ec] = np.nan  # a day without NYSE trading
    tidy = update_data.tidy_download(raw)
    assert list(tidy.columns) == ["Date"] + update_data.TICKERS
    assert tidy["Date"].tolist() == ["22/01/2026", "24/01/2026"]


def test_tidy_download_output_passes_pipeline_validation(tmp_path):
    path = tmp_path / "snapshot.csv"
    update_data.tidy_download(yfinance_like("field_first")).to_csv(path, sep=";", index=False)
    assert len(pipeline.load_price_data(path)) == 3


def test_update_never_overwrites_without_force(tmp_path):
    existing = tmp_path / "adr_prices_daily.csv"
    existing.write_text("frozen", encoding="utf-8")
    with pytest.raises(FileExistsError):
        update_data.resolve_output(existing, "2026-01-28", force=False)
    assert update_data.resolve_output(existing, "2026-01-28", force=True) == existing
    assert update_data.resolve_output(None, "2026-01-28", force=False).name == "adr_prices_20260128.csv"
