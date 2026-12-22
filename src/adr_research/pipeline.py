"""Baseline analysis: the specification reported in the manuscript.

Daily log returns, mean equation with a constant, the S&P 500 return and the
USD/COP return (no AR lags; the exchange rate is aligned by one session, see
``align_exchange_rate``),
GARCH(1,1) / EGARCH(1,1) / GJR-GARCH(1,1) with Student-t innovations, selection
by BIC, 252-day rolling correlation and beta against the S&P 500, and PELT
breakpoints on EC's rolling beta.

The EGARCH candidate is the symmetric form (no leverage term, ``o=0``), as in the
notebook submitted with the manuscript. The leverage form is estimated in
``adr_research.robustness``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller


ADR_COLUMNS = ["EC", "AVAL", "CIB"]
PRICE_COLUMNS = ADR_COLUMNS + ["^GSPC", "COP=X"]
RETURN_COLUMNS = ADR_COLUMNS + ["SP500", "USD_COP"]
EXOG_COLUMNS = ["SP500", "USD_COP"]
BREAK_ADR = "EC"
ROLLING_WINDOW = 252
DATE_FORMAT = "%d/%m/%Y"
BREAK_COST = "l2"
BREAK_PENALTY = 10
BREAK_JUMP = 5  # ruptures default: candidate break points lie on a 5-observation grid
FX_LEAD = 1  # sessions by which the Yahoo USD/COP quote trails the NYSE close
FIGURE_DPI = 300


def load_price_data(csv_path: Path, validate: bool = True) -> pd.DataFrame:
    """Read the semicolon-separated price file (dates as dd/mm/yyyy).

    With ``validate=True`` (default) the run stops on missing values, duplicate
    dates or non-positive prices instead of silently dropping observations.
    """
    df = pd.read_csv(csv_path, sep=";", dtype=str)
    df.columns = [column.strip() for column in df.columns]

    expected_columns = ["Date"] + PRICE_COLUMNS
    missing = [column for column in expected_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    df = df[expected_columns].copy()
    df["Date"] = pd.to_datetime(df["Date"].str.strip(), format=DATE_FORMAT, errors="raise")

    for column in PRICE_COLUMNS:
        cleaned = df[column].str.replace(",", "", regex=False).str.strip()
        df[column] = pd.to_numeric(cleaned, errors="coerce")

    df = df.sort_values("Date").reset_index(drop=True)
    if validate:
        validate_price_data(df)
    return df


def validate_price_data(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` listing every data problem that would bias the returns."""
    problems = []

    for column in ["Date"] + PRICE_COLUMNS:
        n_missing = int(df[column].isna().sum())
        if n_missing:
            problems.append(f"{n_missing} missing or non-numeric value(s) in {column}")

    n_duplicates = int(df.duplicated(subset=["Date"]).sum())
    if n_duplicates:
        problems.append(f"{n_duplicates} duplicate date(s)")

    for column in PRICE_COLUMNS:
        n_bad = int((df[column] <= 0).sum())
        if n_bad:
            problems.append(f"{n_bad} non-positive price(s) in {column}")

    if problems:
        raise ValueError("Price data failed validation: " + "; ".join(problems))


def align_exchange_rate(df: pd.DataFrame, lead: int = FX_LEAD) -> pd.DataFrame:
    """Pair each NYSE close with the USD/COP quote dated ``lead`` sessions later.

    In the Yahoo Finance file the USD/COP quote dated t does not yet reflect the
    information in the NYSE close of t: the S&P 500 return of day t is
    uncorrelated with the USD/COP return dated t (-0.00) and correlated with the
    one dated t+1 (-0.25), and the same holds for the three ADRs (see
    ``fx_timing_table``). The last ``lead`` rows are dropped.
    """
    if lead == 0:
        return df.copy()
    aligned = df.copy()
    aligned["COP=X"] = aligned["COP=X"].shift(-lead)
    return aligned.iloc[:-lead].reset_index(drop=True)


def fx_timing_table(raw_prices: pd.DataFrame, max_shift: int = 2) -> pd.DataFrame:
    """Correlation of each return with the USD/COP return dated k sessions later (k < 0: earlier)."""
    returns = compute_log_returns(raw_prices)
    rows = []
    for series in ADR_COLUMNS + ["SP500"]:
        row = {"series": series}
        for shift in range(-max_shift, max_shift + 1):
            row[f"usd_cop_dated_t{shift:+d}"] = float(returns[series].corr(returns["USD_COP"].shift(-shift)))
        rows.append(row)
    return pd.DataFrame(rows)


def build_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for column in ["Date"] + PRICE_COLUMNS:
        rows.append({"check": f"missing_{column}", "value": int(df[column].isna().sum())})

    rows.extend(
        [
            {"check": "duplicate_dates", "value": int(df.duplicated(subset=["Date"]).sum())},
            {"check": "dates_sorted", "value": bool(df["Date"].is_monotonic_increasing)},
            {"check": "date_min", "value": df["Date"].min().date().isoformat()},
            {"check": "date_max", "value": df["Date"].max().date().isoformat()},
            {"check": "price_rows", "value": int(len(df))},
        ]
    )

    for column in PRICE_COLUMNS:
        rows.append({"check": f"non_positive_{column}", "value": int((df[column] <= 0).sum())})

    return pd.DataFrame(rows)


def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    returns = df[["Date"]].copy()

    for column in PRICE_COLUMNS:
        returns[column] = np.log(df[column]).diff()

    returns = returns.rename(columns={"^GSPC": "SP500", "COP=X": "USD_COP"})
    return returns.dropna().reset_index(drop=True)


def descriptive_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    desc = returns[RETURN_COLUMNS].describe().T
    desc["skew"] = returns[RETURN_COLUMNS].skew()
    desc["kurtosis"] = returns[RETURN_COLUMNS].kurtosis()
    desc.index.name = "series"
    return desc.reset_index()


def run_adf_tests(returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in RETURN_COLUMNS:
        with warnings.catch_warnings():
            # statsmodels >= 0.15 announces a future change of return type
            warnings.simplefilter("ignore", FutureWarning)
            result = adfuller(returns[column].dropna().values, autolag="AIC")
        rows.append(
            {
                "series": column,
                "adf_stat": result[0],
                "p_value": result[1],
                "lags": result[2],
                "nobs": result[3],
                "crit_1pct": result[4]["1%"],
                "crit_5pct": result[4]["5%"],
                "crit_10pct": result[4]["10%"],
                "reject_unit_root_5pct": bool(result[1] < 0.05),
            }
        )

    return pd.DataFrame(rows)


def returns_in_percent(returns: pd.DataFrame) -> pd.DataFrame:
    returns_pct = returns.copy()
    returns_pct[RETURN_COLUMNS] = returns_pct[RETURN_COLUMNS] * 100.0
    return returns_pct


def fit_model(
    y: pd.Series,
    x: pd.DataFrame,
    vol: str,
    p: int = 1,
    q: int = 1,
    o: int = 0,
    dist: str = "t",
):
    model = arch_model(
        y,
        x=x,
        mean="ARX",
        lags=0,
        vol=vol,
        p=p,
        o=o,
        q=q,
        dist=dist,
        rescale=False,
    )
    return model.fit(disp="off", options={"maxiter": 5000})


def fit_garch_family(returns_pct: pd.DataFrame) -> dict[tuple[str, str], object]:
    x = returns_pct[EXOG_COLUMNS]
    results: dict[tuple[str, str], object] = {}

    for adr in ADR_COLUMNS:
        y = returns_pct[adr]
        results[(adr, "GARCH")] = fit_model(y, x, vol="GARCH", p=1, q=1, o=0)
        results[(adr, "EGARCH")] = fit_model(y, x, vol="EGARCH", p=1, q=1, o=0)
        results[(adr, "GJR")] = fit_model(y, x, vol="GARCH", p=1, q=1, o=1)

    return results


def get_param(result, name: str) -> float:
    return float(result.params[name]) if name in result.params.index else np.nan


def get_pvalue(result, name: str) -> float:
    return float(result.pvalues[name]) if name in result.pvalues.index else np.nan


def get_std_err(result, name: str) -> float:
    """Robust (Bollerslev-Wooldridge) standard error, the default of ``arch``."""
    return float(result.std_err[name]) if name in result.std_err.index else np.nan


def persistence(result, model_name: str) -> float:
    """Volatility persistence of a fitted (1,1) model.

    GARCH: alpha + beta. GJR-GARCH: alpha + beta + gamma / 2 (symmetric
    innovations). EGARCH: beta, the autoregressive coefficient of log-variance.
    """
    alpha1 = get_param(result, "alpha[1]")
    beta1 = get_param(result, "beta[1]")
    if model_name.upper().startswith("EGARCH"):
        return beta1
    gamma1 = get_param(result, "gamma[1]")
    return alpha1 + beta1 + (0.0 if np.isnan(gamma1) else gamma1 / 2.0)


def ljung_box_arch_tests(result) -> dict[str, float]:
    """Ljung-Box (10, 20 lags) on standardized and squared residuals, and ARCH-LM (10 lags)."""
    residuals = result.std_resid.dropna()
    lb_resid = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
    lb_sq = acorr_ljungbox(residuals**2, lags=[10, 20], return_df=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        arch_lm = het_arch(residuals, nlags=10)
    return {
        "LB_resid_p10": float(lb_resid["lb_pvalue"].iloc[0]),
        "LB_resid_p20": float(lb_resid["lb_pvalue"].iloc[1]),
        "LB_sq_p10": float(lb_sq["lb_pvalue"].iloc[0]),
        "LB_sq_p20": float(lb_sq["lb_pvalue"].iloc[1]),
        "ARCH_LM_p": float(arch_lm[1]),
    }


def baseline_garch_summary(results: dict[tuple[str, str], object]) -> pd.DataFrame:
    rows = []
    for adr in ADR_COLUMNS:
        result = results[(adr, "GARCH")]
        rows.append(
            {
                "ADR": adr,
                "Model": "GARCH",
                "Converged": bool(result.convergence_flag == 0),
                "Const": get_param(result, "Const"),
                "SP500_beta": get_param(result, "SP500"),
                "USD_COP_gamma": get_param(result, "USD_COP"),
                "alpha1": get_param(result, "alpha[1]"),
                "beta1": get_param(result, "beta[1]"),
                "nu": get_param(result, "nu"),
                "AIC": float(result.aic),
                "BIC": float(result.bic),
            }
        )

    return pd.DataFrame(rows).sort_values("ADR").reset_index(drop=True)


def compare_models(results: dict[tuple[str, str], object]) -> pd.DataFrame:
    rows = []

    for (adr, model_name), result in results.items():
        rows.append(
            {
                "ADR": adr,
                "Model": model_name,
                "Converged": bool(result.convergence_flag == 0),
                "LogLik": float(result.loglikelihood),
                "AIC": float(result.aic),
                "BIC": float(result.bic),
                "alpha1": get_param(result, "alpha[1]"),
                "beta1": get_param(result, "beta[1]"),
                "persistence": persistence(result, model_name),
                "asym_gamma1": get_param(result, "gamma[1]"),
                "nu": get_param(result, "nu"),
                "SP500_beta": get_param(result, "SP500"),
                "USD_COP_gamma": get_param(result, "USD_COP"),
                "SP500_pval": get_pvalue(result, "SP500"),
                "USD_COP_pval": get_pvalue(result, "USD_COP"),
                "Const": get_param(result, "Const"),
                "Const_pval": get_pvalue(result, "Const"),
                "omega": get_param(result, "omega"),
                "omega_pval": get_pvalue(result, "omega"),
                "alpha1_pval": get_pvalue(result, "alpha[1]"),
                "beta1_pval": get_pvalue(result, "beta[1]"),
                "Const_se": get_std_err(result, "Const"),
                "SP500_se": get_std_err(result, "SP500"),
                "USD_COP_se": get_std_err(result, "USD_COP"),
                "omega_se": get_std_err(result, "omega"),
                "alpha1_se": get_std_err(result, "alpha[1]"),
                "beta1_se": get_std_err(result, "beta[1]"),
                "nu_se": get_std_err(result, "nu"),
                "n_obs": int(result.nobs),
            }
        )

    return pd.DataFrame(rows).sort_values(["ADR", "Model"]).reset_index(drop=True)


def diagnostics_table(results: dict[tuple[str, str], object]) -> pd.DataFrame:
    rows = []
    for (adr, model_name), result in results.items():
        rows.append({"ADR": adr, "Model": model_name, **ljung_box_arch_tests(result)})

    return pd.DataFrame(rows).sort_values(["ADR", "Model"]).reset_index(drop=True)


def choose_best_models(comparison: pd.DataFrame, diagnostics: pd.DataFrame) -> pd.DataFrame:
    best = (
        comparison.merge(diagnostics, on=["ADR", "Model"], how="left")
        .query("Converged == True")
        .sort_values(["ADR", "BIC"])
        .groupby("ADR", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    return best


def compute_rolling_metrics(returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rolling_corr = pd.DataFrame({"Date": returns["Date"]})
    rolling_beta = pd.DataFrame({"Date": returns["Date"]})

    for adr in ADR_COLUMNS:
        rolling_corr[adr] = returns[adr].rolling(ROLLING_WINDOW).corr(returns["SP500"])
        covariance = returns[adr].rolling(ROLLING_WINDOW).cov(returns["SP500"])
        variance = returns["SP500"].rolling(ROLLING_WINDOW).var()
        rolling_beta[adr] = covariance / variance

    return rolling_corr, rolling_beta


def pelt_breakpoints(
    values: np.ndarray,
    penalty: float = BREAK_PENALTY,
    cost: str = BREAK_COST,
    jump: int = BREAK_JUMP,
) -> list[int]:
    """PELT segment end indices (1-based, exclusive); the last one is always ``len(values)``.

    The penalty is in the units of the cost function, so for the ``l2`` cost it
    depends on the scale of the series and is comparable only within a series.
    """
    signal = np.asarray(values, dtype=float).reshape(-1, 1)
    return rpt.Pelt(model=cost, jump=jump).fit(signal).predict(pen=penalty)


def detect_breaks(
    series: pd.Series,
    dates: pd.Series,
    penalty: float = BREAK_PENALTY,
    cost: str = BREAK_COST,
    jump: int = BREAK_JUMP,
) -> pd.DataFrame:
    """Date each break by the last observation of the regime that ends there.

    ``ruptures`` always returns the series length as a final marker; it is kept in
    the table with ``is_terminal_marker=True`` and is not a structural break.
    """
    clean = series.dropna().reset_index()
    breakpoints = pelt_breakpoints(clean[series.name].to_numpy(), penalty, cost, jump)

    rows = []
    for breakpoint in breakpoints:
        original_index = int(clean.loc[breakpoint - 1, "index"])
        rows.append(
            {
                "ADR": series.name,
                "break_index_clean": int(breakpoint),
                "original_index": original_index,
                "break_date": pd.Timestamp(dates.loc[original_index]).date().isoformat(),
                "is_terminal_marker": bool(breakpoint == len(clean)),
                "penalty": penalty,
                "cost": cost,
                "jump": jump,
            }
        )

    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_price_levels(df: pd.DataFrame, figure_path: Path) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(df["Date"], df["EC"], label="EC")
    axes[0].plot(df["Date"], df["AVAL"], label="AVAL")
    axes[0].plot(df["Date"], df["CIB"], label="CIB")
    axes[0].set_title("ADR price levels")
    axes[0].set_ylabel("USD")
    axes[0].legend()

    axes[1].plot(df["Date"], df["^GSPC"], color="tab:orange")
    axes[1].set_title("S&P 500 level")
    axes[1].set_ylabel("Index")

    axes[2].plot(df["Date"], df["COP=X"], color="tab:green")
    axes[2].set_title("USD/COP exchange rate")
    axes[2].set_ylabel("COP per USD")
    axes[2].set_xlabel("Date")

    figure.tight_layout()
    figure.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def save_conditional_volatility(
    results: dict[tuple[str, str], object],
    best: pd.DataFrame,
    dates: pd.Series,
    figure_path: Path,
) -> None:
    figure, axes = plt.subplots(len(ADR_COLUMNS), 1, figsize=(12, 10), sharex=True)

    for axis, adr in zip(axes, ADR_COLUMNS):
        chosen_model = best.loc[best["ADR"] == adr, "Model"].iloc[0]
        result = results[(adr, chosen_model)]
        axis.plot(dates, result.conditional_volatility)
        axis.set_title(f"{adr} conditional volatility ({chosen_model})")
        axis.set_ylabel("Percent")

    axes[-1].set_xlabel("Date")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def save_rolling_metrics(
    rolling_corr: pd.DataFrame,
    rolling_beta: pd.DataFrame,
    figure_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

    for adr in ADR_COLUMNS:
        axes[0].plot(rolling_corr["Date"], rolling_corr[adr], label=adr)
        axes[1].plot(rolling_beta["Date"], rolling_beta[adr], label=adr)

    axes[0].set_title(f"Rolling correlation with SP500 (window={ROLLING_WINDOW})")
    axes[0].set_ylabel("Correlation")
    axes[0].legend()

    axes[1].set_title(f"Rolling beta vs SP500 (window={ROLLING_WINDOW})")
    axes[1].set_ylabel("Beta")
    axes[1].set_xlabel("Date")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def save_break_plot(
    rolling_beta: pd.DataFrame,
    break_table: pd.DataFrame,
    figure_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.plot(rolling_beta["Date"], rolling_beta[BREAK_ADR], label=f"{BREAK_ADR} rolling beta")

    plot_breaks = break_table.loc[~break_table["is_terminal_marker"], "break_date"].tolist()
    for break_date in plot_breaks:
        axis.axvline(pd.Timestamp(break_date), linestyle="--", color="tab:red", alpha=0.8)

    axis.set_title(f"{BREAK_ADR} rolling beta with detected breaks")
    axis.set_ylabel("Beta")
    axis.set_xlabel("Date")
    axis.legend()

    figure.tight_layout()
    figure.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)


def build_summary(
    price_data: pd.DataFrame,
    returns: pd.DataFrame,
    adf_results: pd.DataFrame,
    best_models: pd.DataFrame,
    diagnostics: pd.DataFrame,
    break_table: pd.DataFrame,
) -> dict:
    arch_failures = diagnostics.loc[diagnostics["ARCH_LM_p"] < 0.05, ["ADR", "Model", "ARCH_LM_p"]]

    return {
        "sample": {
            "price_rows": int(len(price_data)),
            "return_rows": int(len(returns)),
            "start_date": price_data["Date"].min().date().isoformat(),
            "end_date": price_data["Date"].max().date().isoformat(),
        },
        "stationary_series": adf_results.loc[adf_results["reject_unit_root_5pct"], "series"].tolist(),
        "best_models": dict(zip(best_models["ADR"], best_models["Model"])),
        "arch_failures_under_5pct": [
            {
                "ADR": row["ADR"],
                "Model": row["Model"],
                "ARCH_LM_p": float(row["ARCH_LM_p"]),
            }
            for _, row in arch_failures.iterrows()
        ],
        "ec_break_dates": break_table.loc[~break_table["is_terminal_marker"], "break_date"].tolist(),
    }


def write_summary(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_pipeline(data_path: Path, output_dir: Path, fx_lead: int = FX_LEAD) -> dict:
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_prices = load_price_data(data_path)
    quality_checks = build_quality_checks(raw_prices)
    fx_timing = fx_timing_table(raw_prices)
    price_data = align_exchange_rate(raw_prices, fx_lead)
    returns = compute_log_returns(price_data)
    descriptive = descriptive_statistics(returns)
    adf_results = run_adf_tests(returns)
    returns_pct = returns_in_percent(returns)
    model_results = fit_garch_family(returns_pct)
    baseline_summary = baseline_garch_summary(model_results)
    comparison = compare_models(model_results)
    diagnostics = diagnostics_table(model_results)
    best_models = choose_best_models(comparison, diagnostics)
    rolling_corr, rolling_beta = compute_rolling_metrics(returns)
    ec_breaks = detect_breaks(rolling_beta[BREAK_ADR], rolling_beta["Date"])
    summary = build_summary(price_data, returns, adf_results, best_models, diagnostics, ec_breaks)

    summary["fx_lead"] = fx_lead
    # "price_rows" counts the rows left after the alignment; the file itself has these:
    summary["sample"]["file_price_rows"] = int(len(raw_prices))
    summary["sample"]["file_end_date"] = raw_prices["Date"].max().date().isoformat()

    save_table(quality_checks, tables_dir / "quality_checks.csv")
    save_table(fx_timing, tables_dir / "fx_timing.csv")
    save_table(descriptive, tables_dir / "descriptive_stats.csv")
    save_table(adf_results, tables_dir / "adf_results.csv")
    save_table(baseline_summary, tables_dir / "baseline_garch_params.csv")
    save_table(comparison, tables_dir / "garch_model_comparison.csv")
    save_table(diagnostics, tables_dir / "garch_diagnostics.csv")
    save_table(best_models, tables_dir / "best_models.csv")
    save_table(rolling_corr, tables_dir / "rolling_correlation.csv")
    save_table(rolling_beta, tables_dir / "rolling_beta.csv")
    save_table(ec_breaks, tables_dir / "ec_breaks.csv")

    save_price_levels(price_data, figures_dir / "price_levels.png")
    save_conditional_volatility(
        model_results,
        best_models,
        returns_pct["Date"],
        figures_dir / "conditional_volatility_best_models.png",
    )
    save_rolling_metrics(rolling_corr, rolling_beta, figures_dir / "rolling_metrics.png")
    save_break_plot(rolling_beta, ec_breaks, figures_dir / "ec_breaks.png")
    write_summary(summary, tables_dir / "summary.json")

    return summary
