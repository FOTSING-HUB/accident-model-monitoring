"""Drift of the model inputs and of the model score, measured with PSI (Evidently).

PSI (Population Stability Index) compares two distributions bin by bin:
    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)
0 = identical; 0.10 = worth watching; 0.25 = strong change.

Rules of this project:
  - each month is compared with THE SAME MONTH of 2023 (seasons: night, weather);
  - 'mois' is not used: it is constant inside a batch (quality checks follow it);
  - no p-values: with ~10,000 people a month, a tiny change becomes "significant".
"""
import warnings

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from src.config import PSI_STRONG, PSI_WATCH
from src.quality import as_category
from src.upstream.catboost_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# 0/1 flags are compared as categories: quantile bins do not work on two values.
BINARY = ["weekend", "night", "belt_or_helmet_recorded", "equipment_none", "is_overseas"]
DRIFT_NUMERIC = [c for c in NUMERIC_FEATURES if c not in BINARY] + ["score"]
DRIFT_CATEGORICAL = [c for c in CATEGORICAL_FEATURES if c != "mois"] + BINARY


# Categories with fewer reference rows than this are merged into '__OTHER__' before
# the PSI. Without it, 'dep' (~100 departments, ~100 people each a month) reached
# PSI 0.13 between two random halves of the SAME month: pure sampling noise.
# Values never seen in training are still caught by the quality check.
MIN_CATEGORY_ROWS = 100


def _frame(df: pd.DataFrame, kept: dict | None = None) -> pd.DataFrame:
    cols = [c for c in DRIFT_NUMERIC + DRIFT_CATEGORICAL if c in df.columns]
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c in DRIFT_NUMERIC:
            out[c] = df[c].astype(float)
        else:
            s = as_category(df[c])
            out[c] = s.where(s.isin(kept[c]), "__OTHER__") if kept is not None else s
    return out


def _kept_categories(reference: pd.DataFrame) -> dict:
    kept = {}
    for c in DRIFT_CATEGORICAL:
        if c in reference.columns:
            counts = as_category(reference[c]).value_counts()
            kept[c] = set(counts.index[counts >= MIN_CATEGORY_ROWS])
    return kept


def psi_by_column(current: pd.DataFrame, reference: pd.DataFrame, report_path=None) -> pd.Series:
    """PSI of every monitored column (and of 'score' when present), with Evidently."""
    kept = _kept_categories(reference)
    cur, ref = _frame(current, kept), _frame(reference, kept)
    cols = [c for c in cur.columns if c in ref.columns]
    definition = DataDefinition(numerical_columns=[c for c in cols if c in DRIFT_NUMERIC],
                                categorical_columns=[c for c in cols if c in DRIFT_CATEGORICAL])
    report = Report([DataDriftPreset(columns=cols, method="psi", threshold=PSI_WATCH)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snapshot = report.run(Dataset.from_pandas(cur[cols], data_definition=definition),
                              Dataset.from_pandas(ref[cols], data_definition=definition))
    if report_path is not None:
        snapshot.save_html(str(report_path))
    values = {}
    for metric in snapshot.dict()["metrics"]:
        if metric["config"].get("type", "").endswith("ValueDrift"):
            values[metric["config"]["column"]] = float(metric["value"])
    return pd.Series(values).reindex(cols)


def psi_status(value: float) -> str:
    return "red" if value > PSI_STRONG else "orange" if value >= PSI_WATCH else "green"


def drift_rows(current: pd.DataFrame, reference: pd.DataFrame, report_path=None) -> pd.DataFrame:
    psi = psi_by_column(current, reference, report_path)
    return pd.DataFrame([dict(check="drift", metric="psi_score" if col == "score" else "psi",
                              segment=col, value=value, lower=np.nan, upper=PSI_WATCH,
                              red_limit=PSI_STRONG, status=psi_status(value),
                              reason="vs same month of 2023")
                         for col, value in psi.items()])
