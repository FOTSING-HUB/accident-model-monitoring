"""Process one simulated production month.

Usage (PowerShell, from the repo root):
    python scripts/run_batch.py --month 2024-01
    python scripts/run_batch.py --month 2024-01 --html figures/drift_report_2024-01.html

Running the same month again replaces its rows: no duplicate.
Months must be run in order (the "orange 2 months in a row" rule reads the
previous month); scripts/run_all.py does that for the 24 months.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.batch import run_batch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", required=True, help="YYYY-MM, from 2024-01 to 2025-12")
    parser.add_argument("--html", default=None, help="optional path of an Evidently HTML report")
    args = parser.parse_args()
    print(run_batch(args.month, args.html))


if __name__ == "__main__":
    main()
