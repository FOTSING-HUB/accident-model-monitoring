"""Monthly batch logic shared by build_reference.py, run_batch.py and run_all.py.

Simulated timeline for a batch of month M (for example 2024-03):
  - it runs at the end of M (as_of = last day of M);
  - it scores the people of M with the frozen model -> predictions;
  - it records their real outcome with the date it becomes known:
    accident date + 60 days (ASSUMPTION) -> outcomes;
  - it checks data quality and drift of M -> monitoring_metrics;
  - it computes performance for every earlier month whose outcomes all became
    known since the previous batch -> monitoring_metrics.
"""
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src import storage
from src.alerts import batch_alert, escalate_persistent, watch_list, with_level
from src.config import (GROUP_COL, MODEL_VERSION, MODELS_DIR, OUTCOME_DELAY_DAYS, PROCESSED_DIR,
                        PRODUCTION_YEARS, REFERENCE_YEAR, RESULTS_DIR, TABLES_DIR, TARGET)
from src.drift import drift_rows
from src.performance import monthly_indicators, performance_rows
from src.quality import quality_rows
from src.upstream.catboost_model import CatBoostFrame
from src.upstream.features import add_features

REFERENCE_DIR = RESULTS_DIR / "reference"
PRODUCTION_MONTHS = [f"{y}-{m:02d}" for y in PRODUCTION_YEARS for m in range(1, 13)]
METRIC_COLUMNS = ["batch_month", "measured_month", "available_at", "model_version", "rules_version",
                  "level", "check", "metric", "segment", "value", "lower", "upper", "red_limit",
                  "status", "reason"]


# ---------------------------------------------------------------- time helpers
def month_end(month: str) -> pd.Timestamp:
    return pd.Period(month, freq="M").end_time.normalize()


def previous_month(month: str) -> str:
    return str(pd.Period(month, freq="M") - 1)


def accident_date(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(dict(year=df["year"], month=pd.to_numeric(df["mois"], errors="coerce"),
                               day=pd.to_numeric(df["jour"], errors="coerce")), errors="coerce")


# ---------------------------------------------------------------- data and model
@lru_cache(maxsize=1)
def _persons() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "persons.parquet")


def load_month(month: str) -> pd.DataFrame:
    """People of one calendar month, with the model features."""
    year, m = month.split("-")
    persons = _persons()
    part = persons[(persons["year"] == int(year)) & (persons["mois"] == str(int(m)))]
    return add_features(part).reset_index(drop=True)


@lru_cache(maxsize=1)
def model_and_threshold():
    card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))
    model = CatBoostClassifier().load_model(str(MODELS_DIR / card["model_file"]))
    return model, float(card["threshold"])


def score(df: pd.DataFrame) -> np.ndarray:
    model, _ = model_and_threshold()
    return model.predict_proba(CatBoostFrame().fit(df).transform(df))[:, 1]


# ---------------------------------------------------------------- reference
def read_reference():
    paths = {name: REFERENCE_DIR / f"{name}.csv" for name in
             ("training_categories", "reference_quality", "reference_limits")}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"Reference missing ({missing}). Run: python scripts/build_reference.py")
    ref = {name: pd.read_csv(p, dtype=str if name == "training_categories" else None)
           for name, p in paths.items()}
    ref["frame"] = pd.read_parquet(TABLES_DIR / "reference_2023.parquet")
    return ref


def reference_month(ref_frame: pd.DataFrame, month: str) -> pd.DataFrame:
    """Same calendar month of 2023."""
    return ref_frame[ref_frame["mois"] == str(int(month.split("-")[1]))]


# ---------------------------------------------------------------- one batch
def monitor_month(df: pd.DataFrame, month: str, ref: dict, report_path=None):
    """Quality, scores and drift for the people of one month (no file written).

    Returns (scored df, quality rows, drift rows). Reused by the incident replay.
    """
    quality = quality_rows(df, ref["training_categories"], ref["reference_quality"])
    if (quality["metric"] == "schema").any():
        return df, quality, pd.DataFrame()   # cannot score a broken schema
    df = df.copy()
    _, threshold = model_and_threshold()
    df["score"] = score(df)
    df["decision"] = (df["score"] >= threshold).astype(np.int8)
    drift = drift_rows(df, reference_month(ref["frame"], month), report_path)
    return df, quality, drift


def completed_months(as_of: pd.Timestamp, previous_as_of: pd.Timestamp, outcomes: pd.DataFrame) -> list:
    """Production months whose last outcome became known in (previous_as_of, as_of]."""
    if outcomes.empty:
        return []
    done = outcomes.groupby("month")["outcome_known_at"].max()
    return sorted(m for m, t in done.items()
                  if m in PRODUCTION_MONTHS and previous_as_of < t <= as_of)


def _finish(rows: pd.DataFrame, batch_month: str, measured_month: str, available_at) -> pd.DataFrame:
    rows = rows.copy()
    rows["batch_month"], rows["measured_month"] = batch_month, measured_month
    rows["available_at"] = pd.Timestamp(available_at).date().isoformat()
    rows["model_version"] = MODEL_VERSION
    return rows


def _previous_status(metrics: pd.DataFrame, measured_month: str, check: str) -> pd.DataFrame:
    if metrics.empty:
        return metrics
    return metrics[(metrics["measured_month"] == previous_month(measured_month)) & (metrics["check"] == check)]


def run_batch(month: str, report_path=None) -> dict:
    """Process one month and write the 4 tables. Running it twice gives the same files."""
    if month not in PRODUCTION_MONTHS:
        raise SystemExit(f"{month} is not a simulated production month ({PRODUCTION_MONTHS[0]} to {PRODUCTION_MONTHS[-1]})")
    ref = read_reference()
    as_of = month_end(month)
    df, quality, drift = monitor_month(load_month(month), month, ref, report_path)

    predictions = pd.DataFrame({
        "person_id": df["person_id"], GROUP_COL: df[GROUP_COL], "month": month,
        "model_version": MODEL_VERSION, "score": df["score"], "decision": df["decision"],
        "road_user": df["road_user"], "predicted_at": as_of.date().isoformat()})
    date = accident_date(df)
    outcomes = pd.DataFrame({
        "person_id": df["person_id"], "month": month, TARGET: df[TARGET],
        "accident_date": date, "outcome_known_at": date + pd.Timedelta(days=OUTCOME_DELAY_DAYS)})
    storage.replace_batch("predictions", "month", month, predictions)
    storage.replace_batch("outcomes", "month", month, outcomes)

    metrics = storage.read("monitoring_metrics")
    new = []
    for check, rows in (("quality", quality), ("drift", drift)):
        if not rows.empty:
            rows = escalate_persistent(with_level(rows), _previous_status(metrics, month, check))
            new.append(_finish(rows, month, month, as_of))

    # Performance of the months completed since the previous batch.
    all_outcomes = storage.read("outcomes")
    all_predictions = storage.read("predictions")
    known = all_outcomes[all_outcomes["outcome_known_at"] <= as_of]
    for done in completed_months(as_of, month_end(previous_month(month)), all_outcomes):
        people = all_predictions[all_predictions["month"] == done].merge(
            known[known["month"] == done][["person_id", TARGET]], on="person_id", how="inner")
        rows = with_level(performance_rows(monthly_indicators(people), ref["reference_limits"]))
        prev = _previous_status(pd.concat([metrics] + new, ignore_index=True), done, "performance")
        rows = escalate_persistent(rows, prev)
        available = all_outcomes.loc[all_outcomes["month"] == done, "outcome_known_at"].max()
        new.append(_finish(rows, month, done, available))

    rows = pd.concat(new, ignore_index=True)[METRIC_COLUMNS]
    storage.replace_batch("monitoring_metrics", "batch_month", month, rows)

    # Diagnostic indicators out of band 3 months in a row -> watch list (not an alert).
    measured = sorted(rows.loc[rows["check"] == "performance", "measured_month"].unique())
    history = pd.concat([metrics[metrics["batch_month"] != month] if not metrics.empty else metrics, rows],
                        ignore_index=True)
    watch = watch_list(history, month, measured)
    storage.replace_batch("watchlist", "batch_month", month, watch)

    drift_by_month = {month: rows[rows["check"] == "drift"]}
    for m in measured:
        drift_by_month[m] = history[(history["measured_month"] == m) & (history["check"] == "drift")]
    alert = batch_alert(rows, month, as_of.date().isoformat(), drift_by_month, watch)
    storage.replace_batch("alerts", "batch_month", month, alert)
    alert_rows = rows[rows["level"] == "alert"]
    return {"month": month, "people": len(df), "indicators": len(rows), "alert_indicators": len(alert_rows),
            "status": worst(alert_rows["status"]), "watch": len(watch)}


def worst(statuses) -> str:
    order = {"green": 0, "orange": 1, "red": 2}
    return max(statuses, key=order.get) if len(statuses) else "green"
