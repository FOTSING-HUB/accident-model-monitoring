"""Steps 3-4: build the 2023 reference and freeze the alert limits.

Usage (PowerShell, from the repo root):   python scripts/build_reference.py

Uses the training years (for the list of known categories) and 2023 only.
It never reads 2024 or 2025: the limits are fixed before production starts.

Outputs:
  data/tables/reference_2023.parquet           2023 people with features and score (not on GitHub)
  results/reference/training_categories.csv    every category value seen in 2019-2022
  results/reference/reference_quality.csv      missing / unseen shares per column, 2023 months
  results/reference/reference_monthly.csv      the 12 monthly performance values of 2023
  results/reference/reference_limits.csv       mean, sd and +/- 2 sd limits per indicator
  results/reference/reference_frozen.json      when and from what the limits were built
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.batch import REFERENCE_DIR, model_and_threshold, score  # noqa: E402
from src.config import (MODELS_DIR, PROCESSED_DIR, REFERENCE_YEAR, TABLES_DIR, TARGET,  # noqa: E402
                        TRAIN_YEARS)
from src.performance import monthly_indicators, reference_limits  # noqa: E402
from src.quality import missing_shares, training_categories, unseen_shares  # noqa: E402
from src.upstream.features import add_features  # noqa: E402


def main() -> None:
    persons = pd.read_parquet(PROCESSED_DIR / "persons.parquet")
    persons = persons[persons["year"].isin(TRAIN_YEARS + [REFERENCE_YEAR])]  # never 2024-2025
    train = add_features(persons[persons["year"].isin(TRAIN_YEARS)])
    ref = add_features(persons[persons["year"] == REFERENCE_YEAR]).reset_index(drop=True)

    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    categories = training_categories(train)
    categories.to_csv(REFERENCE_DIR / "training_categories.csv", index=False)

    _, threshold = model_and_threshold()
    ref["score"] = score(ref)
    ref["decision"] = (ref["score"] >= threshold).astype(np.int8)
    step1 = pd.read_parquet(PROCESSED_DIR / "scores.parquet")
    step1 = step1[step1["year"] == REFERENCE_YEAR].set_index("person_id")["score"]
    assert np.allclose(ref.set_index("person_id")["score"].loc[step1.index], step1), \
        "2023 scores differ from step 1"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(TABLES_DIR / "reference_2023.parquet", index=False)

    months = sorted(ref["mois"].unique(), key=int)
    missing = pd.DataFrame({m: missing_shares(ref[ref["mois"] == m]) for m in months})
    unseen = pd.DataFrame({m: unseen_shares(ref[ref["mois"] == m], categories) for m in months})
    quality = pd.DataFrame({"column": missing.index, "missing_mean": missing.mean(axis=1).values,
                            "missing_max": missing.max(axis=1).values})
    quality["unseen_max_2023"] = quality["column"].map(unseen.max(axis=1)).fillna(0.0)
    quality.to_csv(REFERENCE_DIR / "reference_quality.csv", index=False)

    monthly = pd.concat([monthly_indicators(ref[ref["mois"] == m]).assign(month=f"{REFERENCE_YEAR}-{int(m):02d}")
                         for m in months], ignore_index=True)
    monthly.to_csv(REFERENCE_DIR / "reference_monthly.csv", index=False)
    limits = reference_limits(monthly)
    limits.to_csv(REFERENCE_DIR / "reference_limits.csv", index=False)

    card = json.loads((MODELS_DIR / "model_card.json").read_text(encoding="utf-8"))
    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_year": REFERENCE_YEAR,
        "years_read": sorted(int(y) for y in persons["year"].unique()),
        "model_version": card["model_version"], "model_sha256": card["model_sha256"],
        "threshold": threshold,
        "limits_sha256": hashlib.sha256((REFERENCE_DIR / "reference_limits.csv").read_bytes()).hexdigest(),
    }
    (REFERENCE_DIR / "reference_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    print(f"2023 reference: {len(ref):,} people, KSI rate {ref[TARGET].mean():.4f}")
    print(f"training categories: {len(categories):,} (column, value) pairs")
    print("\nlimits for 'all' (2023 mean +/- 2 sd):")
    print(limits[limits["segment"] == "all"].round(4).to_string(index=False))
    print("\nsegments with limits:", sorted(limits["segment"].unique()))
    worst_col = quality.loc[quality["unseen_max_2023"].idxmax()]
    print(f"\nmax share of never-seen values in a 2023 month: {worst_col['unseen_max_2023']:.4f}"
          + (f" ({worst_col['column']})" if worst_col["unseen_max_2023"] > 0 else ""))


if __name__ == "__main__":
    main()
