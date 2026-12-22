"""Run the robustness checks: python adr_robustness.py [--freq weekly] [--no-alternative-cost]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from adr_research import run_robustness
from adr_research.robustness import DAILY_WINDOWS, PENALTIES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Robustness checks for the Colombian ADR analysis.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "adr_prices_daily.csv",
                        help="Path to the semicolon-separated price dataset.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: outputs/robustness, or outputs/robustness_weekly).")
    parser.add_argument("--freq", choices=["daily", "weekly"], default="daily", help="Return frequency.")
    parser.add_argument("--windows", type=int, nargs="+", default=list(DAILY_WINDOWS),
                        help="Rolling windows in trading days; converted to weeks when --freq weekly.")
    parser.add_argument("--penalties", type=float, nargs="+", default=list(PENALTIES), help="PELT penalties.")
    parser.add_argument("--no-alternative-cost", action="store_true",
                        help="Skip the slower rbf-cost search on the baseline series.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or PROJECT_ROOT / "outputs" / ("robustness" if args.freq == "daily" else "robustness_weekly")
    summary = run_robustness(
        args.data,
        output_dir,
        freq=args.freq,
        daily_windows=args.windows,
        penalties=args.penalties,
        alternative_cost=None if args.no_alternative_cost else "rbf",
    )
    print("Robustness checks completed.")
    print(json.dumps(summary, indent=2))
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
