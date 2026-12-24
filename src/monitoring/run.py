"""Compare one season's races with the training data.

    python -m src.monitoring.run --year 2026
Exit code 2 means at least one feature has drifted far enough to look into.
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from src.data.history import load_history, update_history
from src.data.processor import get_feature_columns
from src.monitoring.drift import compute_drift_report, generate_markdown_report

FOLDER = "monitoring"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=pd.Timestamp.now().year)
    args = parser.parse_args()

    update_history([args.year])
    races = load_history([args.year])
    if races.empty:
        print(f"No {args.year} races available yet.")
        return 0
    report = compute_drift_report(races[get_feature_columns()], os.path.join(FOLDER, "reference_stats.json"))
    generate_markdown_report(report, os.path.join(FOLDER, "drift_report.md"))
    with open(os.path.join(FOLDER, "drift_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"{report['overall_status']}: {', '.join(report['alerted_features']) or 'nothing drifted'}")
    return 2 if report["overall_status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
