"""Monthly performance indicators, computed once the real outcomes are known.

PR-AUC depends on the KSI rate (a random model scores the KSI rate), so the
KSI rate is always stored and shown next to it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import MIN_SEGMENT_KSI, SD_ORANGE, SD_RED, TARGET

METRICS = ["pr_auc", "roc_auc", "recall", "precision", "flagged_share", "ksi_rate"]
# Direction that is BAD for the model. None = both directions are worth a look.
BAD_DIRECTION = {"pr_auc": "down", "roc_auc": "down", "recall": "down", "precision": "down",
                 "flagged_share": None, "ksi_rate": None}


def indicators(y, score, decision) -> dict:
    y, score, decision = np.asarray(y), np.asarray(score), np.asarray(decision)
    flagged = decision == 1
    return {
        "pr_auc": average_precision_score(y, score),
        "roc_auc": roc_auc_score(y, score),
        "recall": float(flagged[y == 1].mean()),
        "precision": float(y[flagged].mean()) if flagged.any() else np.nan,
        "flagged_share": float(flagged.mean()),
        "ksi_rate": float(y.mean()),
    }


def monthly_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (segment, metric), for 'all' and every road-user type
    with at least MIN_SEGMENT_KSI KSI cases in the month.

    df: one row per person with KSI, score, decision, road_user.
    """
    rows = []
    groups = [("all", df)] + [(str(k), g) for k, g in df.groupby(df["road_user"].fillna("unknown"))]
    for segment, part in groups:
        cases = int(part[TARGET].sum())
        if segment != "all" and cases < MIN_SEGMENT_KSI:
            continue
        for metric, value in indicators(part[TARGET], part["score"], part["decision"]).items():
            rows.append(dict(segment=segment, metric=metric, value=value,
                             people=len(part), ksi_cases=cases))
    return pd.DataFrame(rows)


def reference_limits(monthly: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of each (metric, segment) over the 12 months of 2023.

    A segment gets limits only if it reaches MIN_SEGMENT_KSI cases in all 12 months.
    """
    stats = (monthly.groupby(["metric", "segment"])["value"]
             .agg(ref_mean="mean", ref_sd="std", n_months="count").reset_index())
    stats = stats[stats["n_months"] == 12].copy()
    stats["lower"] = stats["ref_mean"] - SD_ORANGE * stats["ref_sd"]
    stats["upper"] = stats["ref_mean"] + SD_ORANGE * stats["ref_sd"]
    return stats


def performance_status(metric: str, value: float, mean: float, sd: float) -> tuple[str, float]:
    """(status, red limit) for one value, from the 2023 mean and sd."""
    z = (value - mean) / sd
    bad = BAD_DIRECTION[metric]
    if bad == "down":
        red_limit = mean - SD_RED * sd
        red = z < -SD_RED
    else:
        red_limit = mean + SD_RED * sd if z >= 0 else mean - SD_RED * sd
        red = abs(z) > SD_RED
    if red:
        return "red", red_limit
    return ("orange" if abs(z) > SD_ORANGE else "green"), red_limit


def performance_rows(monthly: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    merged = monthly.merge(limits, on=["metric", "segment"], how="inner")
    rows = []
    for r in merged.itertuples():
        status, red_limit = performance_status(r.metric, r.value, r.ref_mean, r.ref_sd)
        rows.append(dict(check="performance", metric=r.metric, segment=r.segment, value=r.value,
                         lower=r.lower, upper=r.upper, red_limit=red_limit, status=status,
                         reason=f"2023 mean {r.ref_mean:.4f}, sd {r.ref_sd:.4f}; "
                                f"{r.people} people, {r.ksi_cases} KSI"))
    return pd.DataFrame(rows)
