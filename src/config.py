"""Project settings: paths, time periods and seed. Import from here, never hard-code.

Monitoring thresholds are added at step 3-4 and are fixed on the 2023 reference
year only, before 2024 and 2025 are looked at.
"""
from pathlib import Path

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # downloaded ONISR CSVs, never edited
PROCESSED_DIR = DATA_DIR / "processed"  # persons.parquet
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

YEARS = list(range(2019, 2026))
TRAIN_YEARS = [2019, 2020, 2021, 2022]  # train the model, then freeze it
REFERENCE_YEAR = 2023                   # defines "normal" and the alert thresholds
PRODUCTION_YEARS = [2024, 2025]         # 24 simulated monthly batches

TARGET = "KSI"         # 1 = killed or hospitalised > 24 h, 0 = otherwise
GROUP_COL = "Num_Acc"  # accident id: people of one accident always stay together

# --- Monitoring tables (step 2) --------------------------------------------
TABLES_DIR = DATA_DIR / "tables"        # predictions and outcomes, one row per person
MODEL_VERSION = "catboost-v1"
# ASSUMPTION (simulation): the real outcome of a person is known 60 days after
# the accident. Performance for a month is computed only once all its outcomes
# are known.
OUTCOME_DELAY_DAYS = 60

# --- Alert rules (steps 3-4). Fixed on 2023 only, before looking at 2024-2025.
PSI_WATCH = 0.10        # orange
PSI_STRONG = 0.25       # red
UNSEEN_ORANGE = 0.01    # share of values never seen in training (categorical feature)
UNSEEN_RED = 0.05
# Missing share: compared with the highest monthly value of 2023 for the column.
# A max-based rule, because with 12 months many columns have a standard deviation
# close to 0 and a mean +/- k*sd rule would fire on tiny changes.
MISSING_ORANGE_POINTS = 0.02   # more than 2 points above the 2023 maximum
MISSING_RED_POINTS = 0.10      # more than 10 points above the 2023 maximum
SD_ORANGE = 2.0         # performance: beyond 2 standard deviations of 2023
SD_RED = 3.0            # beyond 3 standard deviations, in the bad direction
MIN_SEGMENT_KSI = 100   # a road-user segment is scored only with >= 100 KSI cases

# --- Alert rules v2 (2026-12-30) --------------------------------------------
# Same indicators and same thresholds as v1. Only their ROLE changes:
#   alert level      decides the status of the month (can wake someone up);
#   diagnostic level stored and shown, explains alerts, never colours the month.
# Rule for the split (does not depend on 2024-2025 results): an alert indicator
# measures either the health of the data or the quality of the model itself.
# Why: v1 used ~140 indicators a month and the worst one coloured the month;
# 16 of 22 months were red, 12 of them because of road-user segments only.
# v1 results are kept in results/archive_rules_v1/.
RULES_VERSION = "v2"
ALERT_PERFORMANCE_METRICS = ["pr_auc", "roc_auc", "recall"]   # segment 'all' only
ALERT_DRIFT_METRICS = ["psi_score"]                           # PSI of the model score
# quality checks (schema, unseen, missing) are all alert level
WATCH_MONTHS = 3   # a diagnostic indicator enters the watch list after 3 months in a row
                   # out of its band, on the same side, in the bad direction
