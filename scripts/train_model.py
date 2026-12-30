"""Step 1: train the frozen model on 2019-2022, choose its threshold, score 2023-2025.

Usage (PowerShell, from the repo root):   python scripts/train_model.py

How the threshold is chosen (same logic as the team project):
  1. Split the 2019-2022 ACCIDENTS 80% / 20% (people of one accident stay together).
  2. Fit on the 80%, score the 20% the model has not seen, take the F2-best threshold.
  3. Refit the same settings on 100% of 2019-2022: this is the frozen model.
     It keeps the threshold from step 2. 2023-2025 are never used for any choice.

Outputs:
  models/catboost_v1.cbm               frozen model (not on GitHub)
  models/model_card.json               its identity card (copied to results/)
  data/processed/scores.parquet        one row per person of 2023-2025 (not on GitHub)
  results/model_card.json
  results/model_yearly_performance.csv holdout 2019-2022, then 2023, 2024, 2025
"""
import hashlib
import importlib.metadata as md
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (GROUP_COL, MODELS_DIR, PROCESSED_DIR, PRODUCTION_YEARS,  # noqa: E402
                        RANDOM_STATE, REFERENCE_YEAR, RESULTS_DIR, TARGET, TRAIN_YEARS)
from src.upstream.catboost_model import FINAL_PARAMS, CatBoostFrame, catboost_pipeline  # noqa: E402
from src.upstream.features import add_features  # noqa: E402
from src.upstream.metrics import best_f2_threshold, evaluate  # noqa: E402

MODEL_VERSION = "catboost-v1"
HOLDOUT_SHARE = 0.20
LIBRARIES = ["numpy", "pandas", "scikit-learn", "catboost", "pyarrow"]


def fit(df: pd.DataFrame):
    start = time.time()
    model = catboost_pipeline().fit(df, df[TARGET])
    print(f"  fitted on {len(df):,} people in {time.time() - start:.0f} s")
    return model


def score(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df)[:, 1]


def performance_row(period: str, role: str, y, s, threshold: float) -> dict:
    return {"period": period, "role": role, "people": len(y), "ksi_rate": float(np.mean(y)),
            **evaluate(y, s, threshold)}


def main() -> None:
    persons = add_features(pd.read_parquet(PROCESSED_DIR / "persons.parquet"))
    train = persons[persons["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    later = persons[persons["year"] >= REFERENCE_YEAR].reset_index(drop=True)

    # 1-2. Threshold on held-out accidents of the training years.
    split = GroupShuffleSplit(n_splits=1, test_size=HOLDOUT_SHARE, random_state=RANDOM_STATE)
    fit_idx, hold_idx = next(split.split(train, groups=train[GROUP_COL]))
    fit_part, holdout = train.iloc[fit_idx], train.iloc[hold_idx]
    assert not set(fit_part[GROUP_COL]) & set(holdout[GROUP_COL]), "an accident is on both sides"
    print(f"Threshold model ({1 - HOLDOUT_SHARE:.0%} of the 2019-2022 accidents):")
    holdout_scores = score(fit(fit_part), holdout)
    threshold = best_f2_threshold(holdout[TARGET], holdout_scores)
    print(f"  F2-best threshold on {len(holdout):,} held-out people: {threshold:.4f}")

    # 3. Frozen model on all of 2019-2022.
    print("Frozen model (100% of 2019-2022):")
    model = fit(train)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "catboost_v1.cbm"
    model.named_steps["model"].save_model(str(model_path))

    # Score 2023-2025 with the reloaded file, to prove the saved model is the one used.
    reloaded = CatBoostClassifier().load_model(str(model_path))
    later_scores = reloaded.predict_proba(CatBoostFrame().fit(later).transform(later))[:, 1]
    assert np.allclose(later_scores, score(model, later)), "reloaded model differs"

    scores = later[["person_id", GROUP_COL, "year", "mois", TARGET]].copy()
    scores["score"] = later_scores
    scores["decision"] = (later_scores >= threshold).astype(np.int8)
    scores["model_version"] = MODEL_VERSION
    scores.to_parquet(PROCESSED_DIR / "scores.parquet", index=False)

    rows = [performance_row("2019-2022 holdout", "threshold choice", holdout[TARGET], holdout_scores, threshold)]
    for year in [REFERENCE_YEAR] + PRODUCTION_YEARS:
        part = scores[scores["year"] == year]
        role = "reference" if year == REFERENCE_YEAR else "simulated production"
        rows.append(performance_row(str(year), role, part[TARGET], part["score"], threshold))
    perf = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    perf.to_csv(RESULTS_DIR / "model_yearly_performance.csv", index=False)

    card = {
        "model_version": MODEL_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "probability-like score that a person in a road accident is killed or "
                "hospitalised > 24 h (KSI); ranks situations, does not judge a person",
        "training_period": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}",
        "training_people": len(train),
        "training_accidents": int(train[GROUP_COL].nunique()),
        "training_ksi_rate": float(train[TARGET].mean()),
        "settings": {k: v for k, v in FINAL_PARAMS.items()},
        "settings_source": "team project, final model depth8_fast",
        "threshold": threshold,
        "threshold_rule": f"max F2 on {HOLDOUT_SHARE:.0%} held-out accidents of the training years "
                          f"({len(holdout):,} people), then refit on 100%",
        "score_note": "balanced class weights: the score is not a calibrated probability; "
                      "do not compare the mean score with the real KSI rate",
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "libraries": {lib: md.version(lib) for lib in LIBRARIES},
    }
    for path in (MODELS_DIR / "model_card.json", RESULTS_DIR / "model_card.json"):
        path.write_text(json.dumps(card, indent=2), encoding="utf-8")

    print()
    print(perf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
