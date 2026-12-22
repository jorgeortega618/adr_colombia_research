"""Robustness checks around the baseline analysis.

Three questions, each answered with a table:

1. Two-factor rolling exposure: does the rolling S&P 500 beta change when USD/COP
   enters the rolling regression, and across window lengths?
2. Breakpoint sensitivity: how do the number and dates of PELT breaks move with
   the penalty, the cost function and the search grid?
3. Volatility specification: does the BIC choice survive a wider set of variance
   models, an AR(1) term in the mean and other innovation distributions, and does
   any candidate remove the remaining ARCH effects?

Nothing here feeds the baseline tables; the baseline stays as reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from statsmodels.regression.rolling import RollingOLS

from .pipeline import (
    ADR_COLUMNS,
    BREAK_COST,
    BREAK_JUMP,
    EXOG_COLUMNS,
    FIGURE_DPI,
    PRICE_COLUMNS,
    compute_log_returns,
    get_param,
    ljung_box_arch_tests,
    load_price_data,
    pelt_breakpoints,
    persistence,
    returns_in_percent,
    save_table,
)

DAILY_WINDOWS = (126, 252, 504)
PENALTIES = (3, 5, 8, 10, 12, 15, 20)
TRADING_DAYS_PER_WEEK = 5

# (label, arch volatility name, p, o, q)
VARIANCE_SPECS = (
    ("GARCH(1,1)", "GARCH", 1, 0, 1),
    ("GARCH(2,1)", "GARCH", 2, 0, 1),
    ("GARCH(1,2)", "GARCH", 1, 0, 2),
    ("GARCH(2,2)", "GARCH", 2, 0, 2),
    ("EGARCH(1,1)", "EGARCH", 1, 0, 1),
    ("EGARCH(1,1) leverage", "EGARCH", 1, 1, 1),
    ("GJR-GARCH(1,1)", "GARCH", 1, 1, 1),
)
DISTRIBUTIONS = ("normal", "t", "ged")
MEAN_LAGS = (0, 1)


# ---------------------------------------------------------------- returns and windows
def weekly_log_returns(price_data: pd.DataFrame) -> pd.DataFrame:
    """Friday-to-Friday log returns (last available price of each week)."""
    weekly = price_data.set_index("Date")[PRICE_COLUMNS].resample("W-FRI").last().dropna().reset_index()
    return compute_log_returns(weekly)


def windows_for_frequency(daily_windows, freq: str) -> list[int]:
    """Express windows given in trading days in the periods of ``freq``.

    126 / 252 / 504 trading days are about 25 / 50 / 101 weeks.
    """
    if freq == "daily":
        return [int(w) for w in daily_windows]
    if freq == "weekly":
        return [max(2, round(int(w) / TRADING_DAYS_PER_WEEK)) for w in daily_windows]
    raise ValueError(f"Unknown frequency: {freq!r}")


# ---------------------------------------------------------------- 1. rolling exposure
def rolling_two_factor(returns: pd.DataFrame, windows) -> pd.DataFrame:
    """Rolling OLS of each ADR return on the S&P 500 and USD/COP returns.

    Long table with the two-factor coefficients next to the one-factor beta
    (covariance / variance) and the rolling correlation used in the baseline.
    """
    exog = sm.add_constant(returns[EXOG_COLUMNS])
    frames = []
    for adr in ADR_COLUMNS:
        for window in windows:
            if window >= len(returns):
                continue
            params = RollingOLS(returns[adr], exog, window=window).fit(params_only=True).params
            market_var = returns["SP500"].rolling(window).var()
            frames.append(
                pd.DataFrame(
                    {
                        "Date": returns["Date"],
                        "ADR": adr,
                        "window": window,
                        "alpha": params["const"],
                        "beta_sp500": params["SP500"],
                        "gamma_fx": params["USD_COP"],
                        "beta_sp500_one_factor": returns[adr].rolling(window).cov(returns["SP500"]) / market_var,
                        "corr_sp500": returns[adr].rolling(window).corr(returns["SP500"]),
                    }
                ).dropna()
            )
    return pd.concat(frames, ignore_index=True)


def rolling_summary(rolling: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (adr, window), block in rolling.groupby(["ADR", "window"], sort=False):
        gap = (block["beta_sp500"] - block["beta_sp500_one_factor"]).abs()
        rows.append(
            {
                "ADR": adr,
                "window": window,
                "first_date": block["Date"].min().date().isoformat(),
                "beta_mean": block["beta_sp500"].mean(),
                "beta_sd": block["beta_sp500"].std(),
                "beta_min": block["beta_sp500"].min(),
                "beta_max": block["beta_sp500"].max(),
                "gamma_fx_mean": block["gamma_fx"].mean(),
                "gamma_fx_min": block["gamma_fx"].min(),
                "gamma_fx_max": block["gamma_fx"].max(),
                "mean_abs_gap_vs_one_factor_beta": gap.mean(),
                "max_abs_gap_vs_one_factor_beta": gap.max(),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. breakpoints
def break_dates(values: np.ndarray, dates: pd.Series, penalty: float, cost: str, jump: int) -> list[str]:
    """Break dates (last observation of each regime), without the terminal marker."""
    dates = pd.Series(dates).reset_index(drop=True)
    ends = pelt_breakpoints(values, penalty, cost, jump)
    return [dates[end - 1].date().isoformat() for end in ends if end < len(values)]


MEASURES = ("beta_sp500_one_factor", "beta_sp500", "gamma_fx", "corr_sp500")


def break_sensitivity(
    rolling: pd.DataFrame,
    penalties,
    cost: str = BREAK_COST,
    jump: int = BREAK_JUMP,
    measures=MEASURES,
    windows=None,
) -> pd.DataFrame:
    """Number and dates of breaks for each series and penalty, for one cost and search grid."""
    rows = []
    for (adr, window), block in rolling.groupby(["ADR", "window"], sort=False):
        if windows is not None and window not in windows:
            continue
        for measure in measures:
            values = block[measure].to_numpy()
            for penalty in penalties:
                found = break_dates(values, block["Date"], penalty, cost, jump)
                rows.append(
                    {
                        "ADR": adr,
                        "window": window,
                        "series": measure,
                        "cost": cost,
                        "jump": jump,
                        "penalty": penalty,
                        "n_breaks": len(found),
                        "break_dates": ", ".join(found),
                    }
                )
    return pd.DataFrame(rows)


def consensus_breaks(sensitivity: pd.DataFrame, margin_days: int = 45, min_share: float = 2 / 3) -> pd.DataFrame:
    """Breaks that recur across penalties for the same series, cost and grid.

    Dates from all penalties are grouped when they fall within ``margin_days``
    calendar days of the previous date in the group; a group is kept when it
    contains at least ``min_share`` of the penalties. Because a break found under
    a strict penalty is usually also found under looser ones, this rule mostly
    removes breaks that appear only under the loosest penalties.
    """
    rows = []
    keys = ["ADR", "window", "series", "cost", "jump"]
    for key, block in sensitivity.groupby(keys, sort=False):
        n_penalties = block["penalty"].nunique()
        tagged = sorted(
            (pd.Timestamp(date), penalty)
            for penalty, text in zip(block["penalty"], block["break_dates"])
            for date in (text.split(", ") if text else [])
        )
        groups: list[list[tuple[pd.Timestamp, float]]] = []
        for item in tagged:
            if groups and (item[0] - groups[-1][-1][0]).days <= margin_days:
                groups[-1].append(item)
            else:
                groups.append([item])
        kept = []
        for group in groups:
            if len({penalty for _, penalty in group}) / n_penalties >= min_share:
                kept.append(sorted(date for date, _ in group)[len(group) // 2].date().isoformat())
        rows.append({**dict(zip(keys, key)), "n_penalties": n_penalties, "n_consensus": len(kept), "consensus_breaks": ", ".join(kept)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. volatility grid
def volatility_grid(returns_pct: pd.DataFrame, specs=VARIANCE_SPECS, dists=DISTRIBUTIONS, mean_lags=MEAN_LAGS) -> pd.DataFrame:
    """Fit every candidate and record fit, persistence and residual diagnostics.

    Candidates that fail to estimate are kept in the table with the error text;
    candidates that do not converge are kept and flagged, and are excluded from
    the ranking.
    """
    exog = returns_pct[EXOG_COLUMNS]
    rows = []
    for adr in ADR_COLUMNS:
        for lags in mean_lags:
            for label, vol, p, o, q in specs:
                for dist in dists:
                    row = {"ADR": adr, "mean_ar_lags": lags, "Model": label, "Dist": dist}
                    try:
                        result = arch_model(
                            returns_pct[adr], x=exog, mean="ARX", lags=lags, vol=vol, p=p, o=o, q=q, dist=dist, rescale=False
                        ).fit(disp="off", show_warning=False, options={"maxiter": 5000})
                    except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
                        rows.append({**row, "Converged": False, "error": f"{type(error).__name__}: {error}"})
                        continue
                    rows.append(
                        {
                            **row,
                            "Converged": bool(result.convergence_flag == 0),
                            "n_params": int(len(result.params)),
                            "LogLik": float(result.loglikelihood),
                            "AIC": float(result.aic),
                            "BIC": float(result.bic),
                            "persistence": persistence(result, label) if (p, q) == (1, 1) else _sum_persistence(result),
                            "asym_gamma1": get_param(result, "gamma[1]"),
                            "ar1": get_param(result, f"{adr}[1]"),
                            "SP500_beta": get_param(result, "SP500"),
                            "USD_COP_gamma": get_param(result, "USD_COP"),
                            **ljung_box_arch_tests(result),
                            "error": "",
                        }
                    )
    grid = pd.DataFrame(rows)
    grid["BIC_rank"] = grid.where(grid["Converged"]).groupby(grid["ADR"])["BIC"].rank(method="first")
    return grid.sort_values(["ADR", "BIC_rank"], na_position="last").reset_index(drop=True)


def _sum_persistence(result) -> float:
    """alpha and beta terms of a higher-order symmetric GARCH."""
    return float(sum(value for name, value in result.params.items() if name.startswith(("alpha[", "beta["))))


def grid_highlights(grid: pd.DataFrame) -> pd.DataFrame:
    """Per ADR: the BIC winner, the baseline candidate, and the best candidate without remaining ARCH."""
    rows = []
    converged = grid[grid["Converged"]]
    for adr in ADR_COLUMNS:
        block = converged[converged["ADR"] == adr]
        picks = {"lowest_BIC": block.nsmallest(1, "BIC")}
        clean = block[(block["ARCH_LM_p"] >= 0.05) & (block["LB_sq_p10"] >= 0.05)]
        picks["lowest_BIC_without_remaining_ARCH"] = clean.nsmallest(1, "BIC")
        for role, pick in picks.items():
            if pick.empty:
                rows.append({"ADR": adr, "role": role, "Model": "none"})
            else:
                rows.append({"ADR": adr, "role": role, **pick.iloc[0][["mean_ar_lags", "Model", "Dist", "BIC", "BIC_rank", "persistence", "LB_resid_p10", "LB_sq_p10", "ARCH_LM_p"]].to_dict()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def save_rolling_figure(rolling: pd.DataFrame, consensus: pd.DataFrame, window: int, cost: str, jump: int, figure_path: Path) -> None:
    figure, axes = plt.subplots(2, len(ADR_COLUMNS), figsize=(15, 7), sharex=True)
    for column, adr in enumerate(ADR_COLUMNS):
        block = rolling[(rolling["ADR"] == adr) & (rolling["window"] == window)]
        for row, (measure, label) in enumerate((("beta_sp500", "S&P 500 beta"), ("gamma_fx", "USD/COP gamma"))):
            axis = axes[row, column]
            axis.plot(block["Date"], block[measure], linewidth=1.1)
            match = consensus[
                (consensus["ADR"] == adr) & (consensus["window"] == window) & (consensus["series"] == measure)
                & (consensus["cost"] == cost) & (consensus["jump"] == jump)
            ]
            dates = match["consensus_breaks"].iloc[0].split(", ") if len(match) and match["consensus_breaks"].iloc[0] else []
            for date in dates:
                axis.axvline(pd.Timestamp(date), linestyle="--", color="0.35", linewidth=0.8)
            axis.set_title(f"{adr}: {label} (window={window})")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------- orchestration
def run_robustness(
    data_path: Path,
    output_dir: Path,
    freq: str = "daily",
    daily_windows=DAILY_WINDOWS,
    penalties=PENALTIES,
    alternative_cost: str | None = "rbf",
) -> dict:
    """Write the robustness tables and figure under ``output_dir``.

    Breakpoints are searched on every rolling series with the baseline settings
    (``l2`` cost, 5-observation grid). The one-factor beta at the middle window,
    which is the baseline series, is also searched on the full grid (``jump=1``)
    and, unless ``alternative_cost`` is ``None``, with that cost function.
    """
    tables_dir = Path(output_dir) / "tables"
    figures_dir = Path(output_dir) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    price_data = load_price_data(data_path)
    returns = compute_log_returns(price_data) if freq == "daily" else weekly_log_returns(price_data)
    windows = windows_for_frequency(daily_windows, freq)

    rolling = rolling_two_factor(returns, windows)
    summary_table = rolling_summary(rolling)
    middle_window = windows[len(windows) // 2]
    baseline_series = dict(measures=("beta_sp500_one_factor",), windows=(middle_window,))
    parts = [
        break_sensitivity(rolling, penalties),
        break_sensitivity(rolling, penalties, jump=1, **baseline_series),
    ]
    if alternative_cost:
        parts.append(break_sensitivity(rolling, penalties, cost=alternative_cost, **baseline_series))
    sensitivity = pd.concat(parts, ignore_index=True)
    consensus = consensus_breaks(sensitivity)
    grid = volatility_grid(returns_in_percent(returns))
    highlights = grid_highlights(grid)

    save_table(summary_table, tables_dir / "rolling_two_factor_summary.csv")
    save_table(rolling, tables_dir / "rolling_two_factor.csv")
    save_table(sensitivity, tables_dir / "break_sensitivity.csv")
    save_table(consensus, tables_dir / "break_consensus.csv")
    save_table(grid, tables_dir / "volatility_grid.csv")
    save_table(highlights, tables_dir / "volatility_grid_highlights.csv")

    save_rolling_figure(rolling, consensus, middle_window, BREAK_COST, BREAK_JUMP, figures_dir / "rolling_two_factor_breaks.png")

    summary = {
        "frequency": freq,
        "observations": int(len(returns)),
        "windows": windows,
        "penalties": list(penalties),
        "break_cost": BREAK_COST,
        "alternative_cost": alternative_cost,
        "lowest_BIC": {row["ADR"]: f"{row['Model']} / {row['Dist']} / AR lags={int(row['mean_ar_lags'])}"
                       for _, row in highlights[highlights["role"] == "lowest_BIC"].iterrows()},
        "candidates_estimated": int(len(grid)),
        "candidates_not_converged": int((~grid["Converged"]).sum()),
    }
    (tables_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
