"""Download a new price snapshot from Yahoo Finance.

    python update_data.py                      # writes data/adr_prices_<end date>.csv
    python update_data.py --end 2026-01-28     # fixed end date (exclusive), reproducible
    python update_data.py --output my.csv --force

The snapshot used in the manuscript is ``adr_prices_daily.csv`` in the repository
root. This script never writes there unless that path is passed explicitly together
with ``--force``. Requires ``pip install yfinance``.

Prices are adjusted closes (``auto_adjust=True``). Only dates on which all five
series have a price are kept, so the output passes the pipeline's validation.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

TICKERS = ["EC", "AVAL", "CIB", "^GSPC", "COP=X"]
START_DATE = "2016-02-01"
PROJECT_ROOT = Path(__file__).resolve().parent


def tidy_download(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a ``yfinance.download`` result into Date + one adjusted-close column per ticker.

    Handles the column layouts yfinance has used: a (field, ticker) MultiIndex in
    either order, or flat ticker columns.
    """
    frame = raw
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if "Close" in frame.columns.get_level_values(level):
                frame = frame.xs("Close", axis=1, level=level)
                break
        else:
            raise ValueError("No 'Close' field in the downloaded columns.")

    missing = [ticker for ticker in TICKERS if ticker not in frame.columns]
    if missing:
        raise ValueError(f"Download is missing tickers: {missing}")

    frame = frame[TICKERS].dropna(how="any").sort_index()
    if frame.empty:
        raise ValueError("No date has prices for all five series.")

    tidy = frame.reset_index()
    tidy = tidy.rename(columns={tidy.columns[0]: "Date"})
    tidy["Date"] = pd.to_datetime(tidy["Date"]).dt.strftime("%d/%m/%Y")
    tidy.columns.name = None
    return tidy


def resolve_output(output: Path | None, end: str, force: bool) -> Path:
    path = output or PROJECT_ROOT / "data" / f"adr_prices_{end.replace('-', '')}.csv"
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass --force to overwrite it.")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a dated price snapshot.")
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=dt.date.today().isoformat(), help="End date, exclusive (YYYY-MM-DD).")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing file.")
    args = parser.parse_args()

    output = resolve_output(args.output, args.end, args.force)

    import yfinance as yf  # imported here so the rest of the project runs without it

    raw = yf.download(TICKERS, start=args.start, end=args.end, auto_adjust=True, progress=False)
    tidy = tidy_download(raw)

    output.parent.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(output, sep=";", index=False)
    print(f"{len(tidy)} rows, {tidy['Date'].iloc[0]} to {tidy['Date'].iloc[-1]}, written to {output}")


if __name__ == "__main__":
    main()
