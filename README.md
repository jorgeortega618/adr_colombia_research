# Colombian NYSE ADRs: conditional volatility, dynamic dependence and structural breaks

Code and data for the study of the three Colombian ADRs listed on the NYSE, Ecopetrol (EC),
Grupo Aval (AVAL) and Bancolombia (CIB), against the S&P 500 (`^GSPC`) and the USD/COP exchange
rate (`COP=X`), with daily data from 1 February 2016 to 27 January 2026 (2,509 daily log returns).

## What is in the repository

| Path | Purpose |
|---|---|
| `adr_prices_daily.csv` | Frozen price snapshot used in the manuscript. Do not overwrite it. |
| `adr_colombia_2026.ipynb` | Notebook submitted with the manuscript; kept as the record of that analysis. |
| `adr_pipeline.py`, `src/adr_research/pipeline.py` | Baseline analysis: the specification reported in the manuscript. |
| `adr_robustness.py`, `src/adr_research/robustness.py` | Robustness checks around the baseline. |
| `update_data.py` | Downloads a new, dated snapshot from Yahoo Finance (never touches the frozen file). |
| `outputs/` | Tables and figures of the baseline; `outputs/robustness/` for the robustness checks. |
| `tests/` | Regression tests: the baseline must reproduce the manuscript figures. |
| `docs/contribution_matrix.md` | Positioning of the study against the literature. |

## How to run

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact tested versions
python adr_pipeline.py                   # baseline, a few seconds  -> outputs/tables, outputs/figures
python adr_robustness.py                 # robustness, a few minutes -> outputs/robustness/
python adr_robustness.py --no-alternative-cost   # skips the slow rbf-cost break search
python adr_robustness.py --freq weekly   # weekly returns -> outputs/robustness_weekly/
python -m pytest                         # checks the baseline against the manuscript
```

## Baseline specification

- Daily log returns; percentage units for the volatility models.
- Mean equation: constant + S&P 500 return + USD/COP return, no autoregressive lags.
- Variance candidates: GARCH(1,1), EGARCH(1,1) and GJR-GARCH(1,1), Student-t innovations.
  The EGARCH candidate is the symmetric form, without a leverage term.
- Selection by BIC among converged models: GARCH(1,1) for EC and CIB, EGARCH(1,1) for AVAL.
- Diagnostics: Ljung-Box (10 and 20 lags) on standardized and squared standardized residuals, ARCH-LM (10 lags).
- Rolling correlation and one-factor beta against the S&P 500 over 252 trading days.
- Breakpoints on EC's rolling beta: PELT, least-squares (`l2`) cost, penalty 10, 5-observation search grid.
  Each break is dated by the last observation of the regime that ends. The end-of-sample marker that
  `ruptures` returns is flagged in `ec_breaks.csv` and is not a break.

The data loader stops on missing values, duplicate dates or non-positive prices.

## Robustness checks

`outputs/robustness/tables/` answers three questions.

1. **Does USD/COP change the rolling S&P 500 beta?** (`rolling_two_factor_summary.csv`)
   With the 252-day window the two-factor beta differs from the one-factor beta by 0.012 to 0.017 on
   average across the three ADRs (largest gap 0.14).
2. **How sensitive are the breakpoints?** (`break_sensitivity.csv`, `break_consensus.csv`)
   For EC's 252-day beta with the `l2` cost, penalties 3, 5, 8, 10, 12, 15 and 20 give 9, 7, 5, 5, 4, 1 and 1
   breaks. Searching every observation instead of every fifth leaves the counts unchanged and, at penalty
   10, moves three of the five dates by one to four days. The `rbf` cost gives between 10 and 23 breaks over the same penalties.
   Penalties are in the units of the cost function, so they are comparable only within one series.
3. **Does the volatility choice survive a wider candidate set?** (`volatility_grid.csv`,
   `volatility_grid_highlights.csv`) 126 candidates: seven variance models, with and without an AR(1)
   mean term, under normal, Student-t and GED innovations; all converge.
   - EC and CIB: GARCH(1,1) with Student-t and no AR term has the lowest BIC, as in the baseline.
   - AVAL: symmetric EGARCH(1,1) with Student-t has the lowest BIC, and adding an AR(1) term lowers it further
     (9815.9 against 9834.2) and raises the Ljung-Box p-value at 10 lags from 0.014 to 0.066.
   - EC: the lowest-BIC model keeps significant ARCH effects (ARCH-LM p = 0.002). Fifteen of the 42 EC
     candidates remove them; the best of these by BIC is GARCH(1,2) with GED innovations (BIC 10845.2
     against 10810.6).

Rolling statistics overlap by construction, so a shock enters and leaves the window as a step. Breaks
detected on a rolling series are a description of that series, not a test for change points in the
underlying return process.

## Data notes

- Source: Yahoo Finance. The frozen file stores prices with two decimals; for AVAL, 8.6% of daily returns
  are exactly zero.
- `update_data.py` writes `data/adr_prices_<end date>.csv` with adjusted closes and keeps only dates on which
  all five series have a price. It needs `yfinance` and has not been run against the live service in this
  version; its column handling is covered by tests with simulated downloads.
