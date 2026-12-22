from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adr_research import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Colombian ADR research pipeline outside the notebook."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "adr_prices_daily.csv",
        help="Path to the semicolon-separated price dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory where tables and figures will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(args.data, args.output_dir)

    print("Pipeline completed.")
    print(f"Sample: {summary['sample']['start_date']} to {summary['sample']['end_date']}")
    print(f"Rows: prices={summary['sample']['price_rows']}, returns={summary['sample']['return_rows']}")
    print("Best models by ADR:")
    print(json.dumps(summary["best_models"], indent=2))
    print("EC break dates:")
    print(json.dumps(summary["ec_break_dates"], indent=2))
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
