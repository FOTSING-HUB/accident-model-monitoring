"""End-to-end test on a small FICTIONAL sample created here: no download, no real person.

Trains a tiny model, builds the reference, then runs real monthly batches in a
temporary folder. The project's own data/ and results/ are never touched.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import batch, storage
from src.config import MODEL_VERSION, TARGET
from src.quality import quality_rows
from src.upstream.catboost_model import CATEGORICAL_FEATURES, catboost_pipeline
from src.upstream.features import add_features

ROOT = Path(__file__).resolve().parents[1]
DERIVED = {"mois", "weekday", "road_user", "dep", "catu", "secu1", "secu2"}


def fictional_people(year: int, months, per_month: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(year)
    n = per_month * len(months)
    df = pd.DataFrame({
        "person_id": [f"{year}_{i}" for i in range(n)],
        "Num_Acc": [f"{year}{i // 2:06d}" for i in range(n)],      # two people per accident
        "year": year, "mois": np.repeat([str(m) for m in months], per_month),
        "jour": rng.integers(1, 29, n).astype(str), "hrmn": [f"{h:02d}:15" for h in rng.integers(0, 24, n)],
        "an_nais": year - rng.integers(18, 80, n).astype(float), "dep": rng.choice(["75", "13", "69"], n),
        "catu": "1", "catv": rng.choice(["7", "33", "1"], n, p=[0.7, 0.2, 0.1]),
        "secu1": rng.choice(["0", "1"], n, p=[0.1, 0.9]), "secu2": "0",
        "nbv": 2.0, "vma": rng.choice([50.0, 80.0, 110.0], n)})
    for col in set(CATEGORICAL_FEATURES) - DERIVED:
        df[col] = rng.choice(["1", "2"], n)
    risk = 0.08 + 0.35 * (df["catv"] == "33") + 0.15 * (df["vma"] == 80)
    df[TARGET] = (rng.random(n) < risk).astype("int8")
    return df


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    folders = {"PROCESSED_DIR": tmp / "processed", "MODELS_DIR": tmp / "models",
               "TABLES_DIR": tmp / "tables", "REFERENCE_DIR": tmp / "results" / "reference"}
    for folder in folders.values():
        folder.mkdir(parents=True)
    everyone = pd.concat([fictional_people(2022, range(1, 13)), fictional_people(2023, range(1, 13)),
                          fictional_people(2024, range(1, 5))], ignore_index=True)
    everyone.to_parquet(folders["PROCESSED_DIR"] / "persons.parquet", index=False)

    train = add_features(everyone[everyone["year"] == 2022])
    model = catboost_pipeline(iterations=20, depth=3).fit(train, train[TARGET])
    model.named_steps["model"].save_model(str(folders["MODELS_DIR"] / "tiny.cbm"))
    (folders["MODELS_DIR"] / "model_card.json").write_text(json.dumps(
        {"model_version": MODEL_VERSION, "model_file": "tiny.cbm", "model_sha256": "test", "threshold": 0.5}))
    ref = add_features(everyone[everyone["year"] == 2023])
    ref.assign(score=model.predict_proba(ref)[:, 1])[["person_id", "year", "score"]].to_parquet(
        folders["PROCESSED_DIR"] / "scores.parquet", index=False)

    build_reference = load_script("build_reference")
    with pytest.MonkeyPatch.context() as mp:
        for name, folder in folders.items():
            mp.setattr(batch, name, folder)
            mp.setattr(build_reference, name, folder)
        for name, (path, keys) in list(storage.TABLES.items()):
            parent = folders["TABLES_DIR"] if path.suffix == ".parquet" else tmp / "results"
            mp.setitem(storage.TABLES, name, (parent / path.name, keys))
        batch._persons.cache_clear()
        batch.model_and_threshold.cache_clear()
        build_reference.main()
        for month in ("2024-01", "2024-02", "2024-03", "2024-04"):
            batch.run_batch(month)
        yield folders
    batch._persons.cache_clear()
    batch.model_and_threshold.cache_clear()


def test_limits_never_read_production_years(pipeline):
    frozen = json.loads((pipeline["REFERENCE_DIR"] / "reference_frozen.json").read_text())
    assert max(frozen["years_read"]) == 2023


def test_performance_waits_for_the_outcomes(pipeline):
    m = storage.read("monitoring_metrics")
    perf = m[m["check"] == "performance"]
    assert "2024-01" in set(perf["measured_month"]) and "2024-04" not in set(perf["measured_month"])
    assert (perf["available_at"] > perf["measured_month"] + "-28").all()


def test_running_a_month_twice_changes_nothing(pipeline):
    paths = [path for path, _ in storage.TABLES.values()]
    before = [p.read_bytes() for p in paths]
    batch.run_batch("2024-03")
    assert [p.read_bytes() for p in paths] == before
    assert not storage.read("predictions").duplicated("person_id").any()


def test_month_format_change_is_red(pipeline):
    ref = batch.read_reference()
    healthy = batch.load_month("2024-02")
    status = lambda df: quality_rows(df, ref["training_categories"], ref["reference_quality"]).query(
        "metric == 'unseen_share' and segment == 'mois'")["status"].iloc[0]
    assert status(healthy) == "green"
    assert status(healthy.assign(mois="02")) == "red"
