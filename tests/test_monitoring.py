"""Unit tests on small synthetic data: no download, no real data needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import storage  # noqa: E402
from src.alerts import batch_alert, escalate_persistent, level, watch_list, with_level  # noqa: E402
from src.drift import psi_by_column  # noqa: E402
from src.performance import performance_status  # noqa: E402


def synthetic(n: int, seed: int) -> pd.DataFrame:
    """Fake people with a few model columns, including one with ~100 categories."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.normal(40, 15, n),
        "vma": rng.choice([30, 50, 80, 90, 110, 130], n).astype(float),
        "atm": rng.choice(["1", "2", "3", "8"], n, p=[0.8, 0.1, 0.05, 0.05]),
        "dep": rng.choice([str(d) for d in range(1, 101)], n),
        "night": rng.choice([0.0, 1.0], n, p=[0.85, 0.15]),
    })


def test_psi_same_data_is_below_watch_level():
    data = synthetic(20_000, seed=1)
    half = data.sample(frac=0.5, random_state=2)
    psi = psi_by_column(half, data.drop(half.index))
    assert (psi < 0.10).all(), psi


def test_psi_detects_a_real_shift():
    ref = synthetic(10_000, seed=3)
    cur = synthetic(10_000, seed=4)
    cur["atm"] = np.where(np.arange(len(cur)) % 2 == 0, "2", cur["atm"])  # half the days rain
    assert psi_by_column(cur, ref)["atm"] > 0.25


def test_replace_batch_is_idempotent(tmp_path, monkeypatch):
    path = tmp_path / "predictions.parquet"
    monkeypatch.setitem(storage.TABLES, "predictions", (path, ["month", "person_id"]))
    rows = lambda month: pd.DataFrame({"month": month, "person_id": ["b", "a"], "score": [0.2, 0.7]})
    storage.replace_batch("predictions", "month", "2024-01", rows("2024-01"))
    storage.replace_batch("predictions", "month", "2024-02", rows("2024-02"))
    first = path.read_bytes()
    storage.replace_batch("predictions", "month", "2024-01", rows("2024-01"))
    assert path.read_bytes() == first
    assert len(storage.read("predictions")) == 4


@pytest.mark.parametrize("value, expected", [(0.63, "green"), (0.58, "orange"), (0.55, "red"), (0.70, "orange")])
def test_performance_status(value, expected):
    assert performance_status("pr_auc", value, mean=0.63, sd=0.02)[0] == expected


def test_persistence_only_in_the_bad_direction():
    row = lambda value: pd.DataFrame([dict(check="performance", metric="pr_auc", segment="all", value=value,
                                           lower=0.59, upper=0.67, red_limit=0.57, status="orange", reason="")])
    assert escalate_persistent(row(0.58), row(0.58))["status"].iloc[0] == "red"      # low twice
    assert escalate_persistent(row(0.70), row(0.58))["status"].iloc[0] == "orange"   # better now
    assert escalate_persistent(row(0.70), row(0.70))["status"].iloc[0] == "orange"   # better twice


class FakeBigQuery:
    """Stands in for google.cloud.bigquery.Client: remembers what was loaded."""
    def __init__(self):
        self.tables = {}

    def get_table(self, table_id):
        from google.api_core.exceptions import NotFound
        if table_id not in self.tables:
            raise NotFound(table_id)
        return type("Table", (), {"num_rows": len(self.tables[table_id])})()

    def query(self, text):
        table_id = text.split("`")[1]
        months = sorted(set(self.tables[table_id]["month"].astype(str)))
        rows = [type("Row", (), {"b": m}) for m in months]
        return type("Job", (), {"result": lambda self: rows})()

    def load_table_from_dataframe(self, df, table_id, job_config=None):
        old = self.tables.get(table_id, pd.DataFrame())
        self.tables[table_id] = pd.concat([old, df], ignore_index=True)
        return type("Job", (), {"result": lambda self: None})()


def test_bigquery_load_skips_months_already_there(tmp_path, monkeypatch):
    path = tmp_path / "predictions.parquet"
    monkeypatch.setitem(storage.TABLES, "predictions", (path, ["month", "person_id"]))
    rows = lambda month: pd.DataFrame({"month": month, "person_id": ["a", "b"],
                                       "predicted_at": f"{month}-28", "score": [0.1, 0.9]})
    storage.replace_batch("predictions", "month", "2024-01", rows("2024-01"))
    client = FakeBigQuery()
    first = storage.bq_load_new_batches(client, "p.d", "predictions")
    again = storage.bq_load_new_batches(client, "p.d", "predictions")
    storage.replace_batch("predictions", "month", "2024-02", rows("2024-02"))
    third = storage.bq_load_new_batches(client, "p.d", "predictions")
    assert (first["loaded_rows"], again["loaded_rows"], third["loaded_rows"]) == (2, 0, 2)
    assert len(client.tables["p.d.predictions"]) == 4      # no duplicate


def perf_row(month, metric="pr_auc", segment="all", value=0.58, status="orange"):
    return dict(check="performance", metric=metric, segment=segment, value=value, lower=0.59,
                upper=0.67, red_limit=0.57, status=status, reason="", measured_month=month)


def test_levels_v2():
    assert level(dict(check="quality", metric="missing_share", segment="vma")) == "alert"
    assert level(dict(check="drift", metric="psi_score", segment="score")) == "alert"
    assert level(dict(check="drift", metric="psi", segment="atm")) == "diagnostic"
    assert level(dict(check="performance", metric="pr_auc", segment="all")) == "alert"
    assert level(dict(check="performance", metric="precision", segment="all")) == "diagnostic"
    assert level(dict(check="performance", metric="pr_auc", segment="Pedestrian")) == "diagnostic"


def test_diagnostic_rows_are_never_escalated():
    seg = pd.DataFrame([perf_row("2024-02", segment="Car")])
    assert escalate_persistent(seg, seg)["status"].iloc[0] == "orange"


def test_one_alert_per_batch_and_none_when_alert_level_is_green():
    rows = with_level(pd.DataFrame([perf_row("2024-01"), perf_row("2024-01", metric="recall", value=0.5, status="red"),
                                    perf_row("2024-01", segment="Car", status="red")]))
    alert = batch_alert(rows, "2024-03", "2024-03-31", {}, pd.DataFrame(columns=["segment"]))
    assert len(alert) == 1 and alert["status"].iloc[0] == "red" and alert["n_causes"].iloc[0] == 2
    only_segment = with_level(pd.DataFrame([perf_row("2024-01", segment="Car", status="red")]))
    assert batch_alert(only_segment, "2024-03", "2024-03-31", {}, pd.DataFrame()).empty


def test_watch_list_needs_three_months_same_side():
    low = [perf_row(m, segment="Pedestrian", metric="roc_auc") for m in ("2024-01", "2024-02", "2024-03")]
    assert len(watch_list(pd.DataFrame(low), "2024-05", ["2024-03"])) == 1
    mixed = low[:2] + [perf_row("2024-03", segment="Pedestrian", metric="roc_auc", value=0.70)]
    assert watch_list(pd.DataFrame(mixed), "2024-05", ["2024-03"]).empty
    assert watch_list(pd.DataFrame(low[:2]), "2024-04", ["2024-02"]).empty


def test_recall_above_its_band_gives_a_check_not_a_retraining():
    gain = with_level(pd.DataFrame([perf_row("2024-08", metric="recall", value=0.92)]))
    alert = batch_alert(gain, "2024-10", "2024-10-31", {}, pd.DataFrame(columns=["segment"]))
    assert alert["status"].iloc[0] == "orange"
    assert alert["action"].iloc[0].startswith("Better than usual")
    assert "better than usual" in alert["causes"].iloc[0]
    both = with_level(pd.DataFrame([perf_row("2024-08", metric="recall", value=0.92),
                                    perf_row("2024-08", metric="pr_auc", value=0.58)]))
    assert batch_alert(both, "2024-10", "2024-10-31", {}, pd.DataFrame(columns=["segment"]))["action"].iloc[0].startswith("Review")
