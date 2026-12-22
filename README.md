# Colombian NYSE ADRs: conditional volatility, dynamic dependence and structural breaks

Code and data for the study of the three Colombian ADRs listed on the NYSE, Ecopetrol (EC),
Grupo Aval (AVAL) and Grupo Cibest (CIB, the parent company of Bancolombia since May 2025), against
the S&P 500 (`^GSPC`) and the USD/COP exchange rate (`COP=X`). The frozen file has 2,510 daily prices
from 1 February 2016 to 27 January 2026; after aligning the exchange-rate quote (see below) the
analysis uses 2,508 daily log returns, from 2 February 2016 to 26 January 2026.

## What is in the repository

| Path | Purpose |
|---|---|
| `adr_prices_daily.csv` | Frozen price snapshot used in the article. Do not overwrite it. |
| `adr_colombia_2026_v2.ipynb` | Executed notebook that runs the three scripts below and shows the tables and figures of the article. |
| `adr_colombia_2026.ipynb` | Notebook of the first submission. It uses the USD/COP quote dated on the same day and is kept only as a record; its estimates are superseded. |
| `adr_pipeline.py`, `src/adr_research/pipeline.py` | Baseline analysis: the specification reported in the article. |
| `adr_robustness.py`, `src/adr_research/robustness.py` | Robustness checks around the baseline. |
| `adr_article_outputs.py` | The five tables (Excel), the four figures (JPG, 14 cm, 600 dpi) and `article_values.json` of the article, in `outputs/article`. |
| `update_data.py` | Downloads a new, dated snapshot from Yahoo Finance (never touches the frozen file). |
| `outputs/` | Tables and figures of the baseline; `outputs/robustness/` for the robustness checks. |
| `tests/` | Regression tests: the baseline must reproduce the figures of the article. |
| `docs/contribution_matrix.md` | Positioning of the study against the literature. |

## How to run

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact tested versions
python adr_pipeline.py                   # baseline, a few seconds  -> outputs/tables, outputs/figures
python adr_robustness.py                 # robustness, several minutes -> outputs/robustness/
python adr_robustness.py --no-alternative-cost   # skips the slow rbf-cost break search
python adr_robustness.py --freq weekly   # weekly returns -> outputs/robustness_weekly/
python adr_article_outputs.py            # tables and figures of the article -> outputs/article
python -m pytest                         # checks the baseline against the article
```

## Timing of the exchange-rate quote

The USD/COP return that Yahoo Finance dates on day t is uncorrelated with the S&P 500 return of the same
day (-0.003), whereas the return dated on the following session has a correlation of -0.245 with it; for
the three ADRs the correlations are -0.02 to -0.06 and -0.32 to -0.34 (`outputs/tables/fx_timing.csv`).
The quote dated t+1 is therefore the one that reflects NYSE session t. `align_exchange_rate` pairs each
NYSE close with it (`FX_LEAD = 1`); the last price row, which has no later quote, is dropped.

The first submission used the same-day quote. With it the USD/COP coefficient is between -0.05 and -0.11;
with the aligned quote it is between -0.40 and -0.46 and the BIC falls by 142 to 176 points. A test keeps
the same-day estimates reproducible (`test_same_day_quote_reproduces_first_submission`).

## Baseline specification

- Daily log returns; percentage units for the volatility models.
- Mean equation: constant + S&P 500 return + aligned USD/COP return, no autoregressive lags.
- Variance candidates: GARCH(1,1), EGARCH(1,1) and GJR-GARCH(1,1), Student-t innovations.
  The EGARCH candidate is the symmetric form, without a leverage term.
- Robust (Bollerslev-Wooldridge) standard errors, exported with the estimates.
- Selection by BIC among converged models: GARCH(1,1) for EC and CIB, EGARCH(1,1) for AVAL.
- Diagnostics: Ljung-Box (10 and 20 lags) on standardized and squared standardized residuals, ARCH-LM (10 lags).
- Rolling correlation and one-factor beta against the S&P 500 over 252 trading days.
- Breakpoints on EC's rolling beta: PELT, least-squares (`l2`) cost, penalty 10, 5-observation search grid.
  Each break is dated by the last observation of the regime that ends. The end-of-sample marker that
  `ruptures` returns is flagged in `ec_breaks.csv` and is not a break.

The data loader stops on missing values, duplicate dates or non-positive prices.

## Robustness checks

`outputs/robustness/tables/` answers five questions.

1. **How much does the USD/COP coefficient depend on timing and frequency?** (`fx_timing_specifications.csv`)
   GARCH(1,1)-t in all rows. Same-day quote: -0.05 to -0.11. Aligned quote: -0.40 to -0.46. Aligned quote plus
   the previous and the following session (sum of the three coefficients): -0.83 to -0.95. Weekly returns:
   -0.86 to -1.04, in no case significantly different from -1. The weekly S&P 500 coefficient is 0.43 to 0.49.
2. **Are the coefficients of the mean equation stable?** (`stability_tests.csv`, `subperiod_coefficients.csv`)
   Sup-F test (Andrews, 1993) on the OLS mean equation, central 70% of the sample, p-values from the
   heteroskedasticity-robust fixed-regressor bootstrap of Hansen (2000) with 999 replications: 31.2 for EC
   (p = 0.002), 21.2 for AVAL (p = 0.013) and 26.0 for CIB (p = 0.002). Without the 48 sessions of the 2020
   crash (24 February to 30 April 2020) stability is still rejected: 25.4 (p = 0.001), 8.7 (p = 0.015) and
   20.3 (p = 0.001). Estimated separately, the S&P 500 coefficient is 1.26, 0.67 and 0.90 before the crash
   and 0.73, 0.46 and 0.60 after it (EC, AVAL, CIB); the USD/COP coefficient is -0.38, -0.28 and -0.26
   before and -0.63, -0.56 and -0.69 after (OLS, HC1 standard errors).
3. **Does USD/COP change the rolling S&P 500 beta?** (`rolling_two_factor_summary.csv`)
   With the 252-day window the two-factor beta is lower than the one-factor beta by about 0.11 to 0.12 on
   average (mean betas of 0.90, 0.54 and 0.74 against 1.02, 0.66 and 0.86), and the two series have a
   correlation of at least 0.95.
4. **How sensitive are the breakpoints?** (`break_sensitivity.csv`, `break_consensus.csv`)
   For EC's 252-day beta with the `l2` cost, penalties 3, 5, 8, 10, 12, 15 and 20 give 9, 7, 5, 5, 4, 1 and 1
   breaks; searching every observation leaves the counts unchanged; the `rbf` cost gives between 10 and 23.
   The two-factor beta has a single break (January 2022) from penalty 8 upwards. The only break that every
   setting keeps is the fall of early 2022 (14 January to 1 February). For AVAL and CIB the algorithm marks
   9 March 2020 and March 2021, the entry and the exit of the pandemic sessions from the window.
   Penalties are in the units of the cost function, so they are comparable only within one series.
5. **Does the volatility choice survive a wider candidate set?** (`volatility_grid.csv`,
   `volatility_grid_highlights.csv`) 126 candidates: seven variance models, with and without an AR(1)
   mean term, under normal, Student-t and GED innovations; all converge.
   - EC and CIB: GARCH(1,1) with Student-t and no AR term has the lowest BIC, as in the baseline.
   - AVAL: symmetric EGARCH(1,1) with Student-t has the lowest BIC, and an AR(1) term of -0.076 lowers it
     further (9,653.2 against 9,662.6 on a common sample, `ar1_common_sample.csv`) and raises the Ljung-Box
     p-value at 10 lags from 0.004 to 0.288; at 20 lags it is 0.030.
   - EC: the lowest-BIC model keeps ARCH effects (ARCH-LM p = 0.017). The best model by BIC that passes
     the ARCH-LM test at 5% is GARCH(1,2) with Student-t innovations (BIC 10,674.6 against 10,668.8), and
     it still fails the Ljung-Box test on squared residuals at 20 lags (p = 0.022).
   - Across the 28 Student-t and GED candidates of each ADR the S&P 500 and the USD/COP coefficients move
     by less than 0.04; the half-life of a volatility shock ranges from 13 to 28 days for EC, 13 to 22 for
     AVAL and 4 to 7 for CIB.

Rolling statistics overlap by construction, so a shock enters and leaves the window as a step. Breaks
located on a rolling series are a description of that series, not a test for change points in the
underlying return process; the sup-F test is the formal evidence of instability.

## Data notes

- Source: Yahoo Finance. The frozen file stores prices with two decimals; for AVAL, 8.6% of daily returns
  are exactly zero.
- `update_data.py` writes `data/adr_prices_<end date>.csv` with adjusted closes and keeps only dates on which
  all five series have a price. It needs `yfinance` and has not been run against the live service in this
  version; its column handling is covered by tests with simulated downloads.
