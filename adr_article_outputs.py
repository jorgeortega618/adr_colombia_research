"""Tables and figures of the article, built from the outputs of the two analysis scripts.

    python adr_pipeline.py
    python adr_robustness.py
    python adr_article_outputs.py            # -> outputs/article

Reads outputs/tables and outputs/robustness/tables and uses the package only to recover
the conditional volatility series of the selected models.

Writes Figures/*.jpg (14 cm wide, 600 dpi), Tables/*.xlsx (one table per file) and
article_values.json (the numbers quoted in the text and printed in the tables, full precision).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent, help="Repository folder (default: the folder of this script).")
parser.add_argument("--out", type=Path, default=None, help="Output folder (default: <repo>/outputs/article).")
args = parser.parse_args()
REPO = args.repo.resolve()
OUT = (args.out or REPO / "outputs" / "article").resolve()
sys.path.insert(0, str(REPO / "src"))
from adr_research import pipeline as pl  # noqa: E402

BASE, ROB = REPO / "outputs" / "tables", REPO / "outputs" / "robustness" / "tables"
ADRS = ["EC", "AVAL", "CIB"]
LABEL = {"GARCH": "GARCH(1,1)", "EGARCH": "EGARCH(1,1)", "GJR": "GJR-GARCH(1,1)"}
PENALTIES = [3, 5, 8, 10, 12, 15, 20]

comparison = pd.read_csv(BASE / "garch_model_comparison.csv")
diagnostics = pd.read_csv(BASE / "garch_diagnostics.csv")
best = pd.read_csv(BASE / "best_models.csv")
breaks = pd.read_csv(BASE / "ec_breaks.csv")
beta = pd.read_csv(BASE / "rolling_beta.csv", parse_dates=["Date"]).dropna().set_index("Date")
corr = pd.read_csv(BASE / "rolling_correlation.csv", parse_dates=["Date"]).dropna().set_index("Date")
sensitivity = pd.read_csv(ROB / "break_sensitivity.csv")
grid = pd.read_csv(ROB / "volatility_grid.csv")
two_factor = pd.read_csv(ROB / "rolling_two_factor_summary.csv")
fx_specs = pd.read_csv(ROB / "fx_timing_specifications.csv")
stability = pd.read_csv(ROB / "stability_tests.csv")
subperiods = pd.read_csv(ROB / "subperiod_coefficients.csv")
ar1_common = pd.read_csv(ROB / "ar1_common_sample.csv")
fx_timing = pd.read_csv(BASE / "fx_timing.csv")
descriptive = pd.read_csv(BASE / "descriptive_stats.csv")
adf = pd.read_csv(BASE / "adf_results.csv")
quality = pd.read_csv(BASE / "quality_checks.csv")
selected = dict(zip(best["ADR"], best["Model"]))
break_dates = pd.to_datetime(breaks.loc[~breaks["is_terminal_marker"], "break_date"]).tolist()

values = {"selected": {a: LABEL[selected[a]] for a in ADRS}, "break_dates": [d.date().isoformat() for d in break_dates]}

# ------------------------------------------------------------------ regime means of EC's rolling beta
edges = [beta.index[0]] + break_dates + [beta.index[-1]]
regimes = []
for i in range(len(edges) - 1):
    segment = beta.loc[edges[i]:edges[i + 1], "EC"]
    if i > 0:
        segment = segment.iloc[1:]
    regimes.append({"start": segment.index[0].date().isoformat(), "end": segment.index[-1].date().isoformat(),
                    "n": int(len(segment)), "mean_beta": float(segment.mean())})
values["ec_regimes"] = regimes

# ------------------------------------------------------------------ figures
FIG = OUT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)
CM = 1 / 2.54
COL = {"EC": "#174ea6", "AVAL": "#e8710a", "CIB": "#12a37f"}
LS = {"EC": "-", "AVAL": (0, (4, 1.6)), "CIB": (0, (1, 1))}
INK, MUTED, GRID = "#1a1a1a", "#555555", "#dcdcdc"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def style(ax, ylabel, first="2016-12-15"):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(length=3, width=0.6)
    ax.set_xlim(pd.Timestamp(first), pd.Timestamp("2026-03-15"))


def save(fig, name):
    fig.savefig(FIG / name, dpi=600, format="jpg", pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


def three_series(df, ylabel, name):
    fig, ax = plt.subplots(figsize=(14 * CM, 9 * CM))
    style(ax, ylabel)
    for a in ADRS:
        ax.plot(df.index, df[a], color=COL[a], linestyle=LS[a], linewidth=1.15, label=a)
    ax.legend(loc="upper right", ncol=3, handlelength=3.2, columnspacing=1.6, fontsize=9)
    fig.tight_layout(pad=0.4)
    save(fig, name)


three_series(corr, "Correlation with the S&P 500", "Figure_2_Rolling_correlation.jpg")
three_series(beta, "Beta relative to the S&P 500", "Figure_3_Rolling_beta.jpg")

fig, ax = plt.subplots(figsize=(14 * CM, 9 * CM))
style(ax, "Beta relative to the S&P 500")
ax.plot(beta.index, beta["EC"], color=COL["EC"], linewidth=1.15, label="EC rolling beta")
top = beta["EC"].max() * 1.13
ax.set_ylim(top=top)
for i, d in enumerate(break_dates):
    ax.axvline(d, color=MUTED, linestyle=(0, (5, 3)), linewidth=0.9, label="PELT breakpoint (penalty 10)" if i == 0 else None)
    ax.annotate(d.strftime("%Y-%m-%d"), xy=(d, top), xytext=(-3, -3), textcoords="offset points",
                rotation=90, ha="right", va="top", fontsize=7.5, color=MUTED)
for regime in regimes:
    start, end = pd.Timestamp(regime["start"]), pd.Timestamp(regime["end"])
    ax.hlines(regime["mean_beta"], start, end, color=INK, linewidth=0.8, linestyle=(0, (1, 1.5)),
              label="Mean beta between breakpoints" if regime is regimes[0] else None)
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=3.0, fontsize=8.5)
fig.tight_layout(pad=0.4)
save(fig, "Figure_4_EC_rolling_beta_breakpoints.jpg")

# conditional volatility of the selected models (three stacked panels, one figure)
raw_prices = pl.load_price_data(REPO / "adr_prices_daily.csv")
price_data = pl.align_exchange_rate(raw_prices)
returns = pl.compute_log_returns(price_data)
models = pl.fit_garch_family(pl.returns_in_percent(returns))
fig, axes = plt.subplots(3, 1, figsize=(14 * CM, 11 * CM), sharex=True)
vol_stats = {}
for ax, a in zip(axes, ADRS):
    vol = pd.Series(models[(a, selected[a])].conditional_volatility.to_numpy(), index=returns["Date"])
    style(ax, "Volatility (%)", first="2016-01-15")
    ax.plot(vol.index, vol, color=COL[a], linewidth=0.8)
    ax.text(0.012, 0.86, f"{a}: {LABEL[selected[a]]}", transform=ax.transAxes, fontsize=9, color=INK)
    vol_stats[a] = {"median": float(vol.median()), "max": float(vol.max()), "max_date": vol.idxmax().date().isoformat(),
                    "median_pre_2020": float(vol.loc[:"2019-12-31"].median()), "median_from_2021": float(vol.loc["2021-01-01":].median()),
                    "max_2022": float(vol.loc["2022"].max()), "max_2022_date": vol.loc["2022"].idxmax().date().isoformat(),
                    "max_2025": float(vol.loc["2025"].max()), "max_2025_date": vol.loc["2025"].idxmax().date().isoformat(),
                    "second_max_outside_2020": float(vol.loc["2021-01-01":].max()), "second_max_date": vol.loc["2021-01-01":].idxmax().date().isoformat(),
                    "share_above_3pct": float((vol > 3).mean())}
fig.tight_layout(pad=0.4, h_pad=0.6)
save(fig, "Figure_1_Conditional_volatility.jpg")
values["conditional_volatility"] = vol_stats

# ------------------------------------------------------------------ tables
TAB = OUT / "Tables"
TAB.mkdir(parents=True, exist_ok=True)
F = Font(name="Times New Roman", size=11)
FB = Font(name="Times New Roman", size=11, bold=True)
FI = Font(name="Times New Roman", size=11, italic=True)
THIN = Side(style="thin")
SRC = "Source: Authors' calculations based on daily adjusted prices from Yahoo Finance (2,508 daily log returns, 2 February 2016 to 26 January 2026)."


def write_table(fname, number, title, header, rows, note, widths, formats=None, bold_rows=(), left_cols=2):
    wb = Workbook()
    ws = wb.active
    ws.title = f"Table {number}"
    ws["A1"], ws["A2"] = f"Table {number}", title
    ws["A1"].font, ws["A2"].font = FB, FI
    h = 4
    for j, text in enumerate(header, 1):
        c = ws.cell(row=h, column=j, value=text)
        c.font = FB
        c.alignment = Alignment(horizontal="left" if j <= left_cols else "center", vertical="center", wrap_text=True)
        c.border = Border(top=THIN, bottom=THIN)
    for i, row in enumerate(rows, h + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = FB if (i - h - 1) in bold_rows else F
            c.alignment = Alignment(horizontal="left" if j <= left_cols else "center")
            if isinstance(v, float) or (isinstance(v, str) and v.startswith("=")):
                c.number_format = (formats or {}).get(j, "0.0000")
            if i == h + len(rows):
                c.border = Border(bottom=THIN)
    n = ws.cell(row=h + len(rows) + 2, column=1, value=note)
    n.font = F
    n.alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=n.row, start_column=1, end_row=n.row, end_column=len(header))
    ws.row_dimensions[n.row].height = 15 * (len(note) // 95 + 2)
    ws.row_dimensions[h].height = 32
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[chr(64 + j)].width = w
    wb.save(TAB / fname)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# Table 1: comparison of the three baseline candidates
merged = comparison.merge(diagnostics, on=["ADR", "Model"])
order = [(a, m) for a in ADRS for m in ("GARCH", "EGARCH", "GJR")]
t1 = [merged[(merged.ADR == a) & (merged.Model == m)].iloc[0] for a, m in order]
values["table1"] = [{k: (float(r[k]) if k not in ("ADR", "Model") else r[k]) for k in
                     ["ADR", "Model", "LogLik", "AIC", "BIC", "LB_resid_p10", "LB_resid_p20", "LB_sq_p10", "LB_sq_p20", "ARCH_LM_p"]} | {"selected": selected[r["ADR"]] == r["Model"]} for r in t1]
write_table(
    "Table_1_Volatility_model_comparison.xlsx", 1,
    "Comparison of Conditional Volatility Specifications and Residual Diagnostics, by ADR",
    ["ADR", "Variance model", "Log-likelihood", "AIC", "BIC", "LB(10)", "LB(20)", "LB\u00b2(10)", "LB\u00b2(20)", "ARCH-LM"],
    [[r["ADR"], LABEL[r["Model"]], float(r["LogLik"]), float(r["AIC"]), float(r["BIC"]), float(r["LB_resid_p10"]), float(r["LB_resid_p20"]),
      float(r["LB_sq_p10"]), float(r["LB_sq_p20"]), float(r["ARCH_LM_p"])] for r in t1],
    "Note. Mean equation with a constant, the S&P 500 return and the aligned USD/COP return; Student-t innovations; daily log returns in percentage "
    "units. EGARCH(1,1) is estimated without a leverage term. AIC and BIC are the Akaike and Bayesian information criteria; the specification "
    "selected for each ADR (lowest BIC) is shown in bold. LB(k) and "
    "LB\u00b2(k) are p-values of the Ljung-Box test with k lags on standardized and squared standardized residuals; ARCH-LM is the p-value of "
    "Engle's Lagrange multiplier test (10 lags) on standardized residuals. " + SRC,
    [8, 20, 15, 12, 12, 10, 10, 10, 10, 10], {3: "0.00", 4: "0.00", 5: "0.00"},
    bold_rows=[i for i, r in enumerate(t1) if selected[r["ADR"]] == r["Model"]],
)

# Table 2: estimates of the selected models (coefficient and robust standard error)
import numpy as np  # noqa: E402
PARAMS = [("Const", "Const_se", "Constant (\u03bc)"), ("SP500_beta", "SP500_se", "S&P 500 return (\u03b2)"),
          ("USD_COP_gamma", "USD_COP_se", "USD/COP return (\u03b3)"), ("omega", "omega_se", "\u03c9"),
          ("alpha1", "alpha1_se", "\u03b1"), ("beta1", "beta1_se", "\u03b4"), ("nu", "nu_se", "Student-t degrees of freedom (\u03bd)")]
sel = {a: comparison[(comparison.ADR == a) & (comparison.Model == selected[a])].iloc[0] for a in ADRS}
garch11 = {a: comparison[(comparison.ADR == a) & (comparison.Model == "GARCH")].iloc[0] for a in ADRS}
half_life = lambda p: float(np.log(0.5) / np.log(p))
values["table2"] = {a: {**{k: float(sel[a][k]) for k, _, _ in PARAMS}, **{k: float(sel[a][k]) for _, k, _ in PARAMS},
                        "persistence": float(sel[a]["persistence"]), "half_life": half_life(float(sel[a]["persistence"])),
                        "garch11_persistence": float(garch11[a]["persistence"]), "garch11_half_life": half_life(float(garch11[a]["persistence"])),
                        "n_obs": int(sel[a]["n_obs"]), "beta_t_vs_one": float((sel[a]["SP500_beta"] - 1) / sel[a]["SP500_se"])} for a in ADRS}
rows2 = []
for key, se_key, label in PARAMS:
    row = [label]
    for a in ADRS:
        row += [float(sel[a][key]), float(sel[a][se_key])]
    rows2.append(row)
rows2.append(["Persistence"] + [x for a in ADRS for x in (float(sel[a]["persistence"]), "")])
rows2.append(["Half-life (trading days)"] + [x for a in ADRS for x in (round(values["table2"][a]["half_life"], 1), "")])
write_table(
    "Table_2_Selected_model_estimates.xlsx", 2,
    "Parameter Estimates of the Selected Specification, by ADR",
    ["Parameter"] + [x for a in ADRS for x in (f"{a}: {LABEL[selected[a]]}", "Std. error")],
    rows2,
    "Note. Dependent variable: daily log return of each ADR in percentage units (N = 2,508). Robust (Bollerslev-Wooldridge) standard errors. "
    "Variance equations: \u03c3\u00b2(t) = \u03c9 + \u03b1 \u03b5\u00b2(t-1) + \u03b4 \u03c3\u00b2(t-1) for GARCH(1,1); ln \u03c3\u00b2(t) = \u03c9 + \u03b1 (|z(t-1)| - \u221a(2/\u03c0)) + \u03b4 ln \u03c3\u00b2(t-1) for EGARCH(1,1), "
    "whose \u03c9 and \u03b1 are on the log-variance scale. Persistence is \u03b1 + \u03b4 for GARCH(1,1) and \u03b4 for EGARCH(1,1); the half-life of a volatility shock is ln(0.5)/ln(persistence). " + SRC,
    [44, 16, 11, 18, 11, 16, 11], left_cols=1,
)

# Table 3: USD/COP timing and frequency
SPEC_LABEL = {"daily, quote dated the same day": "Daily, USD/COP dated the same day", "daily, quote aligned (baseline)": "Daily, USD/COP aligned (baseline)",
              "daily, aligned plus adjacent sessions": "Daily, aligned plus adjacent sessions (sum)", "weekly, quote aligned": "Weekly, USD/COP aligned"}
rows3, values["table3_fx"] = [], []
for spec, label in SPEC_LABEL.items():
    row, se_row = [label], ["   (standard error)"]
    for a in ADRS:
        r_ = fx_specs[(fx_specs.ADR == a) & (fx_specs.specification == spec)].iloc[0]
        row += [float(r_["SP500_beta"]), float(r_["USD_COP_gamma"])]
        se_row += [f"({r_['SP500_se']:.3f})", f"({r_['USD_COP_se']:.3f})"]
        values["table3_fx"].append({"ADR": a, "spec": label, "n": int(r_["n_obs"]), "beta": float(r_["SP500_beta"]), "beta_se": float(r_["SP500_se"]),
                                    "gamma": float(r_["USD_COP_gamma"]), "gamma_se": float(r_["USD_COP_se"]), "BIC": float(r_["BIC"]), "persistence": float(r_["persistence"]),
                                    "LB10": float(r_["LB_resid_p10"]), "LB20": float(r_["LB_resid_p20"]), "LB2_10": float(r_["LB_sq_p10"]), "ARCH_LM": float(r_["ARCH_LM_p"])})
    rows3 += [row, se_row]
write_table(
    "Table_3_Exchange_rate_timing.xlsx", 3,
    "Coefficients on the S&P 500 Return (\u03b2) and the USD/COP Return (\u03b3) Under Alternative Timing and Frequency of the Exchange Rate",
    ["Mean-equation specification"] + [x for a in ADRS for x in (f"{a}: \u03b2 (S&P 500)", f"{a}: \u03b3 (USD/COP)")],
    rows3,
    "Note. All rows use GARCH(1,1) with Student-t innovations so that only the mean equation changes. Aligned: the USD/COP return dated one "
    "session after the NYSE close. Adjacent sessions: the aligned return plus those of the previous and the following session; the reported "
    "\u03b3 is the sum of the three coefficients, with its standard error from the robust covariance matrix. Weekly: Friday-to-Friday returns. "
    "N = 2,509, 2,508, 2,506 and 521 from the first to the last row. Robust standard errors in parentheses. For AVAL the baseline row differs "
    "slightly from Table 2, which reports the selected EGARCH(1,1). Source: Authors' calculations based on daily adjusted prices from Yahoo Finance.",
    [44, 15, 15, 15, 15, 15, 15], left_cols=1, formats={j: "0.000" for j in range(2, 8)},
)

# Table 4: breakpoint sensitivity on the 252-day rolling beta
base = sensitivity[sensitivity["window"] == 252]
t4_spec = [("EC", "beta_sp500_one_factor", "l2", 5, "One-factor beta, least-squares cost (baseline)"),
           ("EC", "beta_sp500_one_factor", "l2", 1, "One-factor beta, every observation searched"),
           ("EC", "beta_sp500_one_factor", "rbf", 5, "One-factor beta, kernel (rbf) cost"),
           ("EC", "beta_sp500", "l2", 5, "Two-factor beta (S&P 500 and USD/COP)"),
           ("AVAL", "beta_sp500_one_factor", "l2", 5, "One-factor beta, least-squares cost"),
           ("AVAL", "beta_sp500", "l2", 5, "Two-factor beta (S&P 500 and USD/COP)"),
           ("CIB", "beta_sp500_one_factor", "l2", 5, "One-factor beta, least-squares cost"),
           ("CIB", "beta_sp500", "l2", 5, "Two-factor beta (S&P 500 and USD/COP)")]
rows3, values["table4_breaks"] = [], []
for adr, series, cost, jump, text in t4_spec:
    block = base[(base.ADR == adr) & (base.series == series) & (base.cost == cost) & (base.jump == jump)].set_index("penalty")
    counts = [int(block.loc[p, "n_breaks"]) for p in PENALTIES]
    rows3.append([adr, text] + counts)
    values["table4_breaks"].append({"ADR": adr, "series": series, "cost": cost, "jump": jump, "label": text, "counts": counts,
                                    "dates": {str(p): (block.loc[p, "break_dates"] if isinstance(block.loc[p, "break_dates"], str) else "") for p in PENALTIES}})
write_table(
    "Table_4_Breakpoint_sensitivity.xlsx", 4,
    "Number of Breakpoints Located in the 252-Day Rolling Beta, by PELT Penalty and Search Setting",
    ["ADR", "Series and search setting"] + [f"Penalty {p}" for p in PENALTIES],
    rows3,
    "Note. Number of breakpoints located by the PELT algorithm in the 252-day rolling beta of each ADR relative to the S&P 500. Unless stated "
    "otherwise the cost is least squares and candidate breakpoints lie on a five-observation grid. The setting shown in Figure 4 is the first "
    "row at penalty 10. Penalties are in the units of each cost function and are not comparable between the least-squares and the kernel cost. " + SRC,
    [8, 46, 11, 11, 11, 11, 11, 11, 11],
)

# volatility specification search (reported in the text)
from scipy import stats  # noqa: E402
ok = grid[grid["Converged"]]
search = {}
for a in ADRS:
    block = ok[ok.ADR == a]
    base_t = block[(block.mean_ar_lags == 0) & (block.Dist == "t")].set_index("Model")
    ar1_t = block[(block.mean_ar_lags == 1) & (block.Dist == "t")].set_index("Model")
    tg = block[block.Dist.isin(["t", "ged"])]
    lowest = block.nsmallest(1, "BIC").iloc[0]
    clean = block[(block.ARCH_LM_p >= 0.05) & (block.LB_sq_p10 >= 0.05)].nsmallest(1, "BIC").iloc[0]
    three = base_t.loc[["GARCH(1,1)", "EGARCH(1,1)", "GJR-GARCH(1,1)"], "BIC"].sort_values()
    search[a] = {
        "n_candidates": int((grid.ADR == a).sum()), "n_not_converged": int(((grid.ADR == a) & ~grid["Converged"]).sum()),
        "lowest": {k: (lowest[k] if isinstance(lowest[k], str) else float(lowest[k])) for k in ["mean_ar_lags", "Model", "Dist", "BIC", "persistence", "ar1", "SP500_beta", "USD_COP_gamma", "LB_resid_p10", "LB_resid_p20", "LB_sq_p10", "ARCH_LM_p"]},
        "clean": {k: (clean[k] if isinstance(clean[k], str) else float(clean[k])) for k in ["mean_ar_lags", "Model", "Dist", "BIC", "BIC_rank", "persistence", "LB_sq_p10", "LB_sq_p20", "ARCH_LM_p"]},
        "bic_gap_three_candidates": float(three.iloc[1] - three.iloc[0]), "runner_up": three.index[1],
        "lr_p_egarch_leverage": float(stats.chi2.sf(max(0.0, 2 * (base_t.loc["EGARCH(1,1) leverage", "LogLik"] - base_t.loc["EGARCH(1,1)", "LogLik"])), 1)),
        "lr_p_gjr": float(stats.chi2.sf(max(0.0, 2 * (base_t.loc["GJR-GARCH(1,1)", "LogLik"] - base_t.loc["GARCH(1,1)", "LogLik"])), 1)),
        "beta_range": [float(tg.SP500_beta.min()), float(tg.SP500_beta.max())], "gamma_range": [float(tg.USD_COP_gamma.min()), float(tg.USD_COP_gamma.max())],
        "persistence_range": [float(tg.persistence.min()), float(tg.persistence.max())],
        "t_pass_arch_lm": int((block[block.Dist == "t"].ARCH_LM_p >= 0.05).sum()), "n_t": int((block.Dist == "t").sum()),
        "pass_lb20": int((block.LB_resid_p20 >= 0.05).sum()), "max_lb20": float(block.LB_resid_p20.max()),
        "ar1_selected": {"ar1": float(ar1_t.loc[LABEL[selected[a]], "ar1"]), "BIC": float(ar1_t.loc[LABEL[selected[a]], "BIC"]), "LB10": float(ar1_t.loc[LABEL[selected[a]], "LB_resid_p10"]),
                         "LB20": float(ar1_t.loc[LABEL[selected[a]], "LB_resid_p20"]), "gamma": float(ar1_t.loc[LABEL[selected[a]], "USD_COP_gamma"]), "beta": float(ar1_t.loc[LABEL[selected[a]], "SP500_beta"])},
        "lr_t_vs_normal": float(2 * (base_t.loc["GARCH(1,1)", "LogLik"] - block[(block.mean_ar_lags == 0) & (block.Dist == "normal") & (block.Model == "GARCH(1,1)")].LogLik.iloc[0])),
    }
values["search"] = search
values["stability"] = stability[stability["sample"] == "full"].to_dict("records")
values["stability_without_crash"] = stability[stability["sample"] != "full"].to_dict("records")
values["subperiods"] = subperiods.to_dict("records")
values["ar1_common"] = ar1_common.to_dict("records")
values["half_life_range"] = {}
for a in ADRS:
    block = ok[(ok.ADR == a) & ok.Dist.isin(["t", "ged"])]
    hl_all = np.log(0.5) / np.log(block["persistence"])
    values["half_life_range"][a] = [float(hl_all.min()), float(hl_all.max())]

# Table 5: sub-period estimates of the mean equation
PERIODS = [("before the crash", "Before the crash"), ("crash", "Crash"), ("after the crash", "After the crash")]
rows5, spans = [], []
for key, label in PERIODS:
    block = subperiods[subperiods.period == key].set_index("ADR")
    first, last, n_obs = block["first_date"].iloc[0], block["last_date"].iloc[0], int(block["n_obs"].iloc[0])
    fmt_day = lambda iso: pd.Timestamp(iso).strftime("%-d %B %Y")
    spans.append(f"{label.lower()}, {fmt_day(first)} to {fmt_day(last)}")
    row, se_row = [f"{label} (N = {n_obs:,})"], ["   (standard error)"]
    for a in ADRS:
        row += [float(block.loc[a, "SP500_beta"]), float(block.loc[a, "USD_COP_gamma"])]
        se_row += [f"({block.loc[a, 'SP500_se']:.3f})", f"({block.loc[a, 'USD_COP_se']:.3f})"]
    rows5 += [row, se_row]
write_table(
    "Table_5_Subperiod_estimates.xlsx", 5,
    "Coefficients on the S&P 500 Return (\u03b2) and the USD/COP Return (\u03b3) Before, During and After the Crash of 2020",
    ["Period"] + [x for a in ADRS for x in (f"{a}: \u03b2 (S&P 500)", f"{a}: \u03b3 (USD/COP)")],
    rows5,
    "Note. Ordinary least squares estimates of equation (2) on daily log returns in percentage units, with the aligned USD/COP return. "
    "Heteroskedasticity-robust (HC1) standard errors in parentheses. Periods: " + "; ".join(spans) + ". The crash period covers the sell-off "
    "that began on 24 February 2020 and the weeks that followed. Source: Authors' calculations based on daily adjusted prices from Yahoo Finance.",
    [58, 15, 15, 15, 15, 15, 15], left_cols=1, formats={j: "0.000" for j in range(2, 8)},
)
values["fx_timing_corr"] = fx_timing.to_dict("records")
values["descriptive"] = descriptive.to_dict("records")
values["adf"] = adf.to_dict("records")
values["quality"] = dict(zip(quality["check"], quality["value"]))
values["zero_returns"] = {a: float((returns[a] == 0).mean()) for a in ADRS}
values["sample"] = {"n_prices_raw": int(len(raw_prices)), "n_returns": int(len(returns)), "first_return": returns["Date"].iloc[0].date().isoformat(), "last_return": returns["Date"].iloc[-1].date().isoformat(),
                    "first_price": raw_prices["Date"].iloc[0].date().isoformat(), "last_price": raw_prices["Date"].iloc[-1].date().isoformat()}
def window_stats(df, start, end):
    block = df.loc[start:end]
    return {a: {"min": float(block[a].min()), "max": float(block[a].max()), "mean": float(block[a].mean())} for a in ADRS}
values["rolling"] = {"corr": {"overall_min": corr.min().to_dict(), "overall_max": corr.max().to_dict(), "argmin": {a: corr[a].idxmin().date().isoformat() for a in ADRS}, "argmax": {a: corr[a].idxmax().date().isoformat() for a in ADRS},
                              "covid_plateau": window_stats(corr, "2020-04-01", "2021-02-26"), "y2022": window_stats(corr, "2022-01-01", "2022-12-31"), "late2024_early2025": window_stats(corr, "2024-10-01", "2025-03-31"),
                              "after_apr2025": window_stats(corr, "2025-04-15", "2026-01-31"), "y2017_2018": window_stats(corr, "2017-07-01", "2018-06-30")},
                     "beta": {"overall_min": beta.min().to_dict(), "overall_max": beta.max().to_dict(), "mean": beta.mean().to_dict(), "argmin": {a: beta[a].idxmin().date().isoformat() for a in ADRS},
                              "covid_plateau": window_stats(beta, "2020-04-01", "2021-02-26"), "y2022": window_stats(beta, "2022-01-01", "2022-12-31"), "late2024_early2025": window_stats(beta, "2024-10-01", "2025-03-31"),
                              "after_apr2025": window_stats(beta, "2025-04-15", "2026-01-31"), "first": beta.iloc[0].to_dict(), "last": beta.iloc[-1].to_dict()}}
values["two_factor"] = two_factor.to_dict("records")
(OUT / "article_values.json").write_text(json.dumps(values, indent=1), encoding="utf-8")
print(json.dumps({k: values[k] for k in ("selected", "break_dates", "sample", "zero_returns", "search", "stability")}, indent=1))
