# Source: team project "road-accident-severity" (ESILV), commit f9b60d2
#   https://github.com/Sharankohli/road-accident-severity/blob/f9b60d2/src/features/build_features.py
#   road_user() from .../blob/f9b60d2/src/data/eda.py
# Original authors: Xinyu ZHU (M2, add_features); Sharan Raj JANAKIRAMAN (M1, road_user)
# Reused for the personal extension "accident-model-monitoring" (Dan Fotsing).
# Changes: road_user() copied into this file instead of being imported from eda.py.
# The team repository has no licence: ask teammates before publishing this code.
"""Stateless, leakage-free person-level feature engineering."""

import numpy as np
import pandas as pd


def road_user(df: pd.DataFrame) -> pd.Series:
    """Readable road-user type: pedestrian, or the vehicle the person was in."""
    catv = df["catv"].astype("string")
    groups = {
        "Bicycle": {"1"}, "E-bike": {"80"}, "E-scooter / personal device": {"50", "60"},
        "Moped <50cc": {"2", "30", "41"}, "Motorcycle >50cc": {"31", "32", "33", "34", "42", "43"},
        "Car": {"7"}, "Van": {"10"}, "Heavy goods vehicle": {"13", "14", "15", "16", "17"},
        "Bus / coach": {"37", "38"},
    }
    out = pd.Series("Other / unknown", index=df.index)
    for name, codes in groups.items():
        out[catv.isin(codes)] = name
    out[df["catu"] == "3"] = "Pedestrian"
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a shallow copy with row-wise features and no fitted state.

    Existing columns are shared, not modified; only derived columns are added.
    Call before ``get_splits``. Equipment flags use documented codes only:
    0 = none, 1 = belt, and 2 = helmet. Other codes remain unknown.
    """
    required = {"year", "an_nais", "hrmn", "mois", "jour", "dep", "catu", "catv", "secu1", "secu2"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    out = df.copy(deep=False)
    year = pd.to_numeric(out["year"], errors="coerce")
    birth_year = pd.to_numeric(out["an_nais"], errors="coerce")
    out["age"] = year - birth_year

    hour = pd.to_numeric(out["hrmn"].astype("string").str.slice(0, 2), errors="coerce")
    hour = hour.where(hour.between(0, 23))
    out["hour"] = hour.astype("float64")
    out["night"] = np.where(hour.isna(), np.nan, ((hour >= 22) | (hour < 6)).astype(float))

    date = pd.to_datetime(
        {
            "year": year,
            "month": pd.to_numeric(out["mois"], errors="coerce"),
            "day": pd.to_numeric(out["jour"], errors="coerce"),
        },
        errors="coerce",
    )
    weekday = date.dt.dayofweek
    out["weekday"] = weekday.astype("Int64").astype("string")
    out["weekend"] = np.where(weekday.isna(), np.nan, weekday.ge(5).astype(float))

    users = road_user(out)
    unknown_vehicle = out["catv"].isna() & out["catu"].ne("3")
    out["road_user"] = users.mask(unknown_vehicle, np.nan)

    equipment = out[["secu1", "secu2"]].astype("string")
    belt_or_helmet = equipment.isin({"1", "2"}).any(axis=1)
    explicitly_none = equipment["secu1"].eq("0") & (
        equipment["secu2"].isna() | equipment["secu2"].eq("0")
    )
    equipment_known = belt_or_helmet | explicitly_none
    out["belt_or_helmet_recorded"] = belt_or_helmet.astype("float64").where(equipment_known)
    out["equipment_none"] = explicitly_none.astype("float64").where(equipment_known)

    department = out["dep"].astype("string")
    out["is_overseas"] = department.str.startswith("97").astype("float64").where(department.notna())
    return out