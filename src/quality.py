"""Data-quality checks, run on every batch BEFORE any statistic.

Three checks, per model input column:
  schema   the column exists and has the expected type (numeric or text)
  missing  share of missing values, compared with the highest monthly share of 2023
  unseen   share of values never seen in the training years (categorical columns)
"""
import numpy as np
import pandas as pd

from src.config import (MISSING_ORANGE_POINTS, MISSING_RED_POINTS, UNSEEN_ORANGE,
                        UNSEEN_RED)
from src.upstream.catboost_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def as_category(s: pd.Series) -> pd.Series:
    """Text form used for categories everywhere (same as the model: missing = '__MISSING__')."""
    return s.astype("string").fillna("__MISSING__").astype(str)


def training_categories(train: pd.DataFrame) -> pd.DataFrame:
    """Every (column, value) seen in the training years, missing included."""
    rows = [(col, v) for col in CATEGORICAL_FEATURES for v in sorted(as_category(train[col]).unique())]
    return pd.DataFrame(rows, columns=["column", "value"])


def schema_problems(df: pd.DataFrame) -> dict:
    """{column: problem} for missing columns or wrong types; empty dict = schema ok."""
    problems = {}
    for col in FEATURES:
        if col not in df.columns:
            problems[col] = "column missing"
        elif col in NUMERIC_FEATURES and not pd.api.types.is_numeric_dtype(df[col]):
            problems[col] = f"expected numeric, got {df[col].dtype}"
    return problems


def missing_shares(df: pd.DataFrame) -> pd.Series:
    return pd.Series({col: float(df[col].isna().mean()) for col in FEATURES if col in df.columns})


def unseen_shares(df: pd.DataFrame, categories: pd.DataFrame) -> pd.Series:
    known = categories.groupby("column")["value"].apply(set)
    return pd.Series({col: float((~as_category(df[col]).isin(known[col])).mean())
                      for col in CATEGORICAL_FEATURES if col in df.columns})


def quality_rows(df: pd.DataFrame, categories: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """One row per (check, column) with value, limits and status.

    reference: one row per column with missing_max (highest monthly missing share in 2023).
    """
    rows = []
    for col, problem in schema_problems(df).items():
        rows.append(dict(check="quality", metric="schema", segment=col, value=np.nan,
                         lower=np.nan, upper=np.nan, red_limit=np.nan, status="red", reason=problem))

    ref = reference.set_index("column")["missing_max"]
    for col, share in missing_shares(df).items():
        orange, red = ref[col] + MISSING_ORANGE_POINTS, ref[col] + MISSING_RED_POINTS
        status = "red" if share > red else "orange" if share > orange else "green"
        rows.append(dict(check="quality", metric="missing_share", segment=col, value=share,
                         lower=np.nan, upper=orange, red_limit=red, status=status,
                         reason=f"2023 max {ref[col]:.3f}"))

    for col, share in unseen_shares(df, categories).items():
        status = "red" if share > UNSEEN_RED else "orange" if share > UNSEEN_ORANGE else "green"
        rows.append(dict(check="quality", metric="unseen_share", segment=col, value=share,
                         lower=np.nan, upper=UNSEEN_ORANGE, red_limit=UNSEEN_RED, status=status,
                         reason="values never seen in 2019-2022"))
    return pd.DataFrame(rows)
