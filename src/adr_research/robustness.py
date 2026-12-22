"""Robustness checks around the baseline analysis.

Five questions, each answered with a table:

1. Two-factor rolling exposure: does the rolling S&P 500 beta change when USD/COP
   enters the rolling regression, and across window lengths?
2. Breakpoint sensitivity: how do the number and dates of PELT breaks move with
   the penalty, the cost function and the search grid?
3. Volatility specification: does the BIC choice survive a wider set of variance
   models, an AR(1) term in the mean and other innovation distributions, and does
   any candidate remove the remaining ARCH effects?

4. Exchange-rate timing: how does the USD/COP coefficient change with the dating
   of the quote, with adjacent sessions added, and at weekly frequency?
5. Stability: does a sup-F test reject constant coefficients in the return
   regression itself (not in a rolling statistic), with and without the sessions
   of the 2020 crash, and how do the coefficients differ before and after it?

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
    FX_LEAD,
    align_exchange_rate,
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
# The sell-off that began on 24 February 2020 and the weeks that followed, until the end of April.
CRASH_WINDOW = ("2020-02-24", "2020-04-30")
# Variance model selected by BIC in the baseline, used for the AR(1) comparison.
SELECTED_VARIANCE = {"EC": "GARCH", "AVAL": "EGARCH", "CIB": "GARCH"}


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


# ---------------------------------------------------------------- 4. exchange-rate timing
def _garch_t(y: pd.Series, x: pd.DataFrame):
    return arch_model(y, x=x, mean="ARX", lags=0, vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(
        disp="off", show_warning=False, options={"maxiter": 5000}
    )


def fx_timing_specifications(raw_prices: pd.DataFrame, fx_lead: int = FX_LEAD) -> pd.DataFrame:
    """USD/COP coefficient under four treatments of the quote's timing.

    All rows use the same variance model, GARCH(1,1) with Student-t innovations,
    so that only the mean equation changes. ``adjacent`` adds the USD/COP returns
    of the previous and following sessions to the aligned one and reports the sum
    of the three coefficients with its standard error (Dimson, 1979).
    """
    same_day = returns_in_percent(compute_log_returns(raw_prices))
    aligned_prices = align_exchange_rate(raw_prices, fx_lead)
    aligned = returns_in_percent(compute_log_returns(aligned_prices))
    adjacent = aligned.assign(FX_prev=aligned["USD_COP"].shift(1), FX_next=aligned["USD_COP"].shift(-1)).dropna()
    weekly = returns_in_percent(weekly_log_returns(aligned_prices))

    designs = [
        ("daily, quote dated the same day", same_day, ["USD_COP"]),
        ("daily, quote aligned (baseline)", aligned, ["USD_COP"]),
        ("daily, aligned plus adjacent sessions", adjacent, ["FX_prev", "USD_COP", "FX_next"]),
        ("weekly, quote aligned", weekly, ["USD_COP"]),
    ]
    rows = []
    for adr in ADR_COLUMNS:
        for label, data, fx_columns in designs:
            result = _garch_t(data[adr], data[["SP500"] + fx_columns])
            ones = np.array([1.0 if name in fx_columns else 0.0 for name in result.params.index])
            gamma = float(ones @ result.params.to_numpy())
            gamma_se = float(np.sqrt(ones @ result.param_cov.to_numpy() @ ones))
            rows.append(
                {
                    "ADR": adr,
                    "specification": label,
                    "n_obs": int(result.nobs),
                    "SP500_beta": float(result.params["SP500"]),
                    "SP500_se": float(result.std_err["SP500"]),
                    "USD_COP_gamma": gamma,
                    "USD_COP_se": gamma_se,
                    "BIC": float(result.bic),
                    "persistence": persistence(result, "GARCH"),
                    **ljung_box_arch_tests(result),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 5. stability of the return regression
def _sup_f(y: np.ndarray, design: np.ndarray, trim: float) -> tuple[float, int]:
    n, k = design.shape
    xx = np.einsum("ti,tj->tij", design, design).cumsum(axis=0)
    xy = (design * y[:, None]).cumsum(axis=0)
    yy = float(y @ y)
    ssr_full = yy - xy[-1] @ np.linalg.solve(xx[-1], xy[-1])
    best, where = -np.inf, -1
    for t in range(int(np.floor(trim * n)), int(np.ceil((1 - trim) * n))):
        xx2, xy2 = xx[-1] - xx[t - 1], xy[-1] - xy[t - 1]
        ssr_split = yy - xy[t - 1] @ np.linalg.solve(xx[t - 1], xy[t - 1]) - xy2 @ np.linalg.solve(xx2, xy2)
        f_stat = (ssr_full - ssr_split) / k / (ssr_split / (n - 2 * k))
        if f_stat > best:
            best, where = f_stat, t
    return float(best), where


def stability_tests(returns_pct: pd.DataFrame, trim: float = 0.15, replications: int = 999, seed: int = 20260127) -> pd.DataFrame:
    """Sup-F test of constant coefficients in r_i = a + b r_SP500 + c r_USDCOP + u.

    The statistic is the largest Chow F over all break dates in the central
    ``1 - 2 * trim`` of the sample (Andrews, 1993). Its p-value comes from the
    heteroskedasticity-robust fixed-regressor bootstrap of Hansen (2000): the OLS
    residuals are multiplied by standard normal draws and the statistic is
    recomputed on the same regressors.
    """
    rng = np.random.default_rng(seed)
    design = np.column_stack([np.ones(len(returns_pct)), returns_pct["SP500"].to_numpy(), returns_pct["USD_COP"].to_numpy()])
    rows = []
    for adr in ADR_COLUMNS:
        y = returns_pct[adr].to_numpy()
        statistic, split = _sup_f(y, design, trim)
        residuals = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        draws = np.array([_sup_f(residuals * rng.standard_normal(len(y)), design, trim)[0] for _ in range(replications)])
        before = np.linalg.lstsq(design[:split], y[:split], rcond=None)[0]
        after = np.linalg.lstsq(design[split:], y[split:], rcond=None)[0]
        rows.append(
            {
                "ADR": adr,
                "sup_F": statistic,
                "bootstrap_p": float((1 + (draws >= statistic).sum()) / (replications + 1)),
                "bootstrap_critical_5pct": float(np.quantile(draws, 0.95)),
                "bootstrap_critical_1pct": float(np.quantile(draws, 0.99)),
                "date_of_max": returns_pct["Date"].iloc[split].date().isoformat(),
                "beta_before": float(before[1]),
                "beta_after": float(after[1]),
                "gamma_before": float(before[2]),
                "gamma_after": float(after[2]),
                "n_obs": int(len(y)),
                "trim": trim,
                "replications": replications,
            }
        )
    return pd.DataFrame(rows)


def stability_with_and_without_crash(returns_pct: pd.DataFrame, crash=None, **kwargs) -> pd.DataFrame:
    """Sup-F test on the full sample and on the sample without the sessions of the 2020 crash."""
    crash = crash or CRASH_WINDOW
    dates = pd.to_datetime(returns_pct["Date"])
    outside = ~((dates >= crash[0]) & (dates <= crash[1]))
    full = stability_tests(returns_pct, **kwargs)
    full.insert(1, "sample", "full")
    reduced = stability_tests(returns_pct[outside].reset_index(drop=True), **kwargs)
    reduced.insert(1, "sample", f"without {crash[0]} to {crash[1]}")
    return pd.concat([full, reduced], ignore_index=True)


def subperiod_coefficients(returns_pct: pd.DataFrame, crash=None) -> pd.DataFrame:
    """OLS estimates of r_i = a + b r_SP500 + c r_USDCOP + u before, during and after the 2020 crash.

    Standard errors are heteroskedasticity-robust (HC1).
    """
    crash = crash or CRASH_WINDOW
    dates = pd.to_datetime(returns_pct["Date"])
    periods = [
        ("before the crash", dates < crash[0]),
        ("crash", (dates >= crash[0]) & (dates <= crash[1])),
        ("after the crash", dates > crash[1]),
        ("full sample", pd.Series(True, index=returns_pct.index)),
        ("full sample without the crash", ~((dates >= crash[0]) & (dates <= crash[1]))),
    ]
    rows = []
    for label, mask in periods:
        block = returns_pct[mask.to_numpy()]
        design = sm.add_constant(block[["SP500", "USD_COP"]])
        for adr in ADR_COLUMNS:
            fit = sm.OLS(block[adr], design).fit(cov_type="HC1")
            rows.append(
                {
                    "ADR": adr,
                    "period": label,
                    "first_date": pd.to_datetime(block["Date"]).iloc[0].date().isoformat(),
                    "last_date": pd.to_datetime(block["Date"]).iloc[-1].date().isoformat(),
                    "n_obs": int(len(block)),
                    "SP500_beta": float(fit.params["SP500"]),
                    "SP500_se": float(fit.bse["SP500"]),
                    "USD_COP_gamma": float(fit.params["USD_COP"]),
                    "USD_COP_se": float(fit.bse["USD_COP"]),
                }
            )
    return pd.DataFrame(rows)


def ar1_common_sample(returns_pct: pd.DataFrame, selected: dict[str, str] | None = None) -> pd.DataFrame:
    """Selected variance model with and without an AR(1) term, both on the sample that the lag leaves."""
    selected = selected or SELECTED_VARIANCE
    x = returns_pct[["SP500", "USD_COP"]]
    rows = []
    for adr in ADR_COLUMNS:
        vol = selected[adr]
        fits = {
            0: arch_model(returns_pct[adr].iloc[1:], x=x.iloc[1:], mean="ARX", lags=0, vol=vol, p=1, o=0, q=1, dist="t").fit(disp="off"),
            1: arch_model(returns_pct[adr], x=x, mean="ARX", lags=1, vol=vol, p=1, o=0, q=1, dist="t").fit(disp="off"),
        }
        ar_name = [name for name in fits[1].params.index if name.endswith("[1]") and not name.startswith(("alpha", "beta", "gamma"))][0]
        for lags, fit in fits.items():
            tests = ljung_box_arch_tests(fit)
            rows.append(
                {
                    "ADR": adr,
                    "Model": vol,
                    "mean_ar_lags": lags,
                    "n_obs": int(fit.nobs),
                    "LogLik": float(fit.loglikelihood),
                    "BIC": float(fit.bic),
                    "ar1": float(fit.params[ar_name]) if lags else np.nan,
                    "ar1_se": float(fit.std_err[ar_name]) if lags else np.nan,
                    **tests,
                }
            )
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
    fx_lead: int = FX_LEAD,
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

    raw_prices = load_price_data(data_path)
    price_data = align_exchange_rate(raw_prices, fx_lead)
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
    fx_timing = fx_timing_specifications(raw_prices, fx_lead)
    stability = stability_with_and_without_crash(returns_in_percent(returns))
    subperiods = subperiod_coefficients(returns_in_percent(returns))

    save_table(summary_table, tables_dir / "rolling_two_factor_summary.csv")
    save_table(rolling, tables_dir / "rolling_two_factor.csv")
    save_table(sensitivity, tables_dir / "break_sensitivity.csv")
    save_table(consensus, tables_dir / "break_consensus.csv")
    save_table(grid, tables_dir / "volatility_grid.csv")
    save_table(highlights, tables_dir / "volatility_grid_highlights.csv")
    save_table(fx_timing, tables_dir / "fx_timing_specifications.csv")
    save_table(stability, tables_dir / "stability_tests.csv")
    save_table(subperiods, tables_dir / "subperiod_coefficients.csv")
    if freq == "daily":
        save_table(ar1_common_sample(returns_in_percent(returns)), tables_dir / "ar1_common_sample.csv")

    save_rolling_figure(rolling, consensus, middle_window, BREAK_COST, BREAK_JUMP, figures_dir / "rolling_two_factor_breaks.png")

    summary = {
        "frequency": freq,
        "fx_lead": fx_lead,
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
