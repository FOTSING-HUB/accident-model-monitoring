"""Replay the 24 simulated production months in order, then summarise.

Usage (PowerShell, from the repo root):   python scripts/run_all.py

Starts from empty tables, so the replay is reproducible. Saves 2 Evidently HTML
reports only (first and last month): each one weighs several MB.

Outputs: the 4 tables (see src/storage.py) and results/monthly_status.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import storage  # noqa: E402
from src.batch import PRODUCTION_MONTHS, run_batch, worst  # noqa: E402
from src.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402

ARCHIVE_V1 = RESULTS_DIR / "archive_rules_v1"

HTML_MONTHS = {PRODUCTION_MONTHS[0], PRODUCTION_MONTHS[-1]}


def summary() -> pd.DataFrame:
    """One row per production month. Status = worst ALERT-level indicator (rules v2)."""
    metrics = storage.read("monitoring_metrics")
    watch = storage.read("watchlist")
    rows = []
    for month in PRODUCTION_MONTHS:
        m = metrics[metrics["measured_month"] == month]
        alert = m[m["level"] == "alert"]
        data = alert[alert["check"].isin(["quality", "drift"])]
        perf = alert[alert["check"] == "performance"]
        row = {"month": month,
               "data_status": worst(data["status"]),
               "performance_status": worst(perf["status"]) if len(perf) else "pending"}
        known = [row["data_status"]] + ([row["performance_status"]] if len(perf) else [])
        row["overall_status"] = worst(known)
        diag = m[m["level"] == "diagnostic"]
        row["diagnostic_orange"] = int((diag["status"] == "orange").sum())
        row["diagnostic_red"] = int((diag["status"] == "red").sum())
        row["watch_list_entries"] = int((watch["measured_month"] == month).sum()) if len(watch) else 0
        glob = m[(m["check"] == "performance") & (m["segment"] == "all")].set_index("metric")["value"]
        for metric in ("pr_auc", "roc_auc", "recall", "ksi_rate"):
            row[metric] = glob.get(metric)
        rows.append(row)
    return pd.DataFrame(rows)


def chance_signals_per_month(n_indicators: int, p: float = 0.0455) -> float:
    """Probability that at least one of n independent statistical indicators leaves its
    +/- 2 sd band by chance alone in a month (normal approximation, P(|z| > 2) = 0.0455)."""
    return 1 - (1 - p) ** n_indicators


def compare_rules(v2: pd.DataFrame) -> pd.DataFrame:
    """v1 (archived) against v2, plus what chance alone would give with each version."""
    v1 = pd.read_csv(ARCHIVE_V1 / "monthly_status.csv")
    known1 = v1[v1["performance_status"] != "pending"]
    known2 = v2[v2["performance_status"] != "pending"]
    v1_alerts = len(pd.read_csv(ARCHIVE_V1 / "alerts.csv"))
    v2_alerts = len(storage.read("alerts"))
    perf_v1 = storage.read("monitoring_metrics")
    perf_v1 = perf_v1[(perf_v1["check"] == "performance") & (perf_v1["measured_month"] == "2024-01")]
    n_stat_v1 = len(perf_v1)                                   # all sd-based indicators of a month
    n_stat_v2 = int((perf_v1["level"] == "alert").sum())       # sd-based indicators that can alert
    rows = []
    for version, table, n_lines, n_stat in (("v1", known1, v1_alerts, n_stat_v1), ("v2", known2, v2_alerts, n_stat_v2)):
        counts = table["overall_status"].value_counts()
        rows.append({"rules_version": version, "months_with_outcomes": len(table),
                     "red_months": int(counts.get("red", 0)), "orange_months": int(counts.get("orange", 0)),
                     "green_months": int(counts.get("green", 0)), "alert_lines": n_lines,
                     "sd_based_indicators_that_colour_the_month": n_stat,
                     "chance_of_a_signal_in_a_healthy_month": round(chance_signals_per_month(n_stat), 3)})
    return pd.DataFrame(rows)


def main() -> None:
    for name in ("predictions", "outcomes", "monitoring_metrics", "alerts", "watchlist"):
        path = storage.TABLES[name][0]
        if path.exists():
            path.unlink()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for month in PRODUCTION_MONTHS:
        html = FIGURES_DIR / f"drift_report_{month}.html" if month in HTML_MONTHS else None
        print(run_batch(month, html))
    table = summary()
    table.to_csv(RESULTS_DIR / "monthly_status.csv", index=False)
    print()
    print(table.round(4).to_string(index=False))
    if (ARCHIVE_V1 / "monthly_status.csv").exists():
        rules = compare_rules(table)
        rules.to_csv(RESULTS_DIR / "rules_comparison.csv", index=False)
        print()
        print(rules.to_string(index=False))


if __name__ == "__main__":
    main()
