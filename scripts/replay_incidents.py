"""Step 5: replay SIMULATED incidents on a copy of one 2024 month.

Usage (PowerShell, from the repo root):   python scripts/replay_incidents.py

A monitoring that never fired proves nothing. Here a copy of a healthy month
(2024-03, all green) is damaged on purpose, then run through the same checks.
Nothing is written to the real tables: results go to results/incidents/ only,
and every row says simulated = True.

Incidents
  format_change   'mois' coded '03' instead of '3', as in the official files from 2022
                  (a real case of the team project, fixed there in clean.py)
  vma_missing     speed limit 'vma' empty for 30% of the people (broken field)
  more_motorbikes twice as many motorcyclists (different population)

Outputs:
  results/incidents/incident_summary.csv   one row per incident: detection and impact
  results/incidents/incident_checks.csv    every non-green check of every incident
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.batch import _persons, monitor_month, read_reference, worst  # noqa: E402
from src.config import RANDOM_STATE, RESULTS_DIR, TARGET  # noqa: E402
from src.performance import indicators, performance_rows, monthly_indicators  # noqa: E402
from src.upstream.features import add_features, road_user  # noqa: E402

MONTH = "2024-03"
OUT_DIR = RESULTS_DIR / "incidents"


def raw_month(month: str) -> pd.DataFrame:
    year, m = month.split("-")
    p = _persons()
    return p[(p["year"] == int(year)) & (p["mois"] == str(int(m)))].reset_index(drop=True)


def format_change(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["mois"] = out["mois"].str.zfill(2)          # '3' -> '03'
    return out


def vma_missing(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    rng = np.random.default_rng(RANDOM_STATE)
    out.loc[rng.random(len(out)) < 0.30, "vma"] = np.nan
    return out


def more_motorbikes(raw: pd.DataFrame) -> pd.DataFrame:
    moto = raw[road_user(raw) == "Motorcycle >50cc"].copy()
    moto["person_id"] = moto["person_id"] + "_copy"
    return pd.concat([raw, moto], ignore_index=True)


INCIDENTS = {
    "none (healthy month)": lambda raw: raw.copy(),
    "format_change": format_change,
    "vma_missing": vma_missing,
    "more_motorbikes": more_motorbikes,
}
EXPECTED = {
    "none (healthy month)": "nothing",
    "format_change": "quality red",
    "vma_missing": "quality and drift",
    "more_motorbikes": "drift of road_user",
}


def main() -> None:
    ref = read_reference()
    summary, checks = [], []
    base = None
    for name, damage in INCIDENTS.items():
        df = add_features(damage(raw_month(MONTH)))
        scored, quality, drift = monitor_month(df, MONTH, ref)
        perf = indicators(scored[TARGET], scored["score"], scored["decision"])
        perf_status = performance_rows(monthly_indicators(scored), ref["reference_limits"])
        if base is None:
            base = perf
        rows = pd.concat([quality, drift, perf_status], ignore_index=True)
        flagged = rows[rows["status"] != "green"]
        signal = lambda check: ", ".join(
            f"{r.metric}:{r.segment}={r.value:.3f} ({r.status})"
            for r in flagged[flagged["check"] == check].sort_values("value", ascending=False).head(4).itertuples())
        value = lambda check, metric, segment: rows.loc[
            (rows["check"] == check) & (rows["metric"] == metric) & (rows["segment"] == segment), "value"].sum()
        summary.append({
            "simulated": True, "incident": name, "month_copied": MONTH, "people": len(scored),
            "expected": EXPECTED[name],
            "quality_status": worst(quality["status"]), "quality_signals": signal("quality"),
            "drift_status": worst(drift["status"]) if len(drift) else "not run",
            "drift_signals": signal("drift"),
            "performance_status": worst(perf_status["status"]), "performance_signals": signal("performance"),
            "detected_before_outcomes": worst(pd.concat([quality["status"], drift["status"]])) != "green",
            "pr_auc": perf["pr_auc"], "pr_auc_change": perf["pr_auc"] - base["pr_auc"],
            "recall": perf["recall"], "recall_change": perf["recall"] - base["recall"],
            "flagged_share": perf["flagged_share"], "ksi_rate": perf["ksi_rate"],
            # The exact values behind each expected reaction, green or not.
            "unseen_mois": value("quality", "unseen_share", "mois"),
            "missing_vma": value("quality", "missing_share", "vma"),
            "psi_vma": value("drift", "psi", "vma"),
            "psi_road_user": value("drift", "psi", "road_user"),
            "psi_score": value("drift", "psi_score", "score"),
            "road_user_motorcycle_share": float((scored["road_user"] == "Motorcycle >50cc").mean()),
        })
        checks.append(flagged.assign(simulated=True, incident=name))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summary)
    table.to_csv(OUT_DIR / "incident_summary.csv", index=False, float_format="%.6g")
    pd.concat(checks, ignore_index=True).to_csv(OUT_DIR / "incident_checks.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    for r in table.itertuples():
        print(f"\n=== SIMULATED incident: {r.incident} (copy of {r.month_copied}, {r.people:,} people)")
        print(f"  expected: {r.expected}")
        print(f"  quality     {r.quality_status:7} {r.quality_signals}")
        print(f"  drift       {r.drift_status:7} {r.drift_signals}")
        print(f"  performance {r.performance_status:7} {r.performance_signals}")
        print(f"  PR-AUC {r.pr_auc:.4f} ({r.pr_auc_change:+.4f})   recall {r.recall:.4f} ({r.recall_change:+.4f})"
              f"   flagged {r.flagged_share:.3f}   KSI rate {r.ksi_rate:.3f}")
        print(f"  values: unseen mois {r.unseen_mois:.3f} | missing vma {r.missing_vma:.3f} | PSI vma {r.psi_vma:.3f}"
              f" | PSI road_user {r.psi_road_user:.3f} | PSI score {r.psi_score:.3f}"
              f" | motorcyclists {r.road_user_motorcycle_share:.3f}")


if __name__ == "__main__":
    main()
