"""Local storage of the monitoring tables (BigQuery is added at step 6).

Every write REPLACES the rows of the batch being written, then sorts, so that
running the same month twice gives exactly the same files (idempotent).

  predictions          data/tables/predictions.parquet   one row per person (not on GitHub)
  outcomes             data/tables/outcomes.parquet      one row per person (not on GitHub)
  monitoring_metrics   results/monitoring_metrics.csv    one row per indicator, month, segment
  alerts               results/alerts.csv                one row per monthly batch with an alert (rules v2)
  watchlist            results/watchlist.csv             diagnostic indicators out of band 3 months in a row
"""
from pathlib import Path

import pandas as pd

from src.config import RESULTS_DIR, RULES_VERSION, TABLES_DIR

TABLES = {
    "predictions": (TABLES_DIR / "predictions.parquet", ["month", "person_id"]),
    "outcomes": (TABLES_DIR / "outcomes.parquet", ["month", "person_id"]),
    "monitoring_metrics": (RESULTS_DIR / "monitoring_metrics.csv",
                           ["batch_month", "measured_month", "check", "metric", "segment"]),
    "alerts": (RESULTS_DIR / "alerts.csv", ["batch_month"]),
    "watchlist": (RESULTS_DIR / "watchlist.csv", ["batch_month", "measured_month", "metric", "segment"]),
}


def _path(name: str) -> Path:
    return TABLES[name][0]


def read(name: str) -> pd.DataFrame:
    path = _path(name)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"segment": str})


def replace_batch(name: str, batch_col: str, batch_value: str, rows: pd.DataFrame) -> None:
    """Remove the rows of this batch, add the new ones, sort, save."""
    path, keys = TABLES[name]
    old = read(name)
    if not old.empty:
        old = old[old[batch_col].astype(str) != str(batch_value)]
    parts = [p for p in (old, rows) if not p.empty]
    table = pd.concat(parts, ignore_index=True) if parts else rows.iloc[0:0]  # keeps the header
    if not table.empty:
        table = table.sort_values(keys, kind="mergesort").reset_index(drop=True)
        dupes = table.duplicated(keys)
        if dupes.any():
            raise RuntimeError(f"{name}: {dupes.sum()} duplicated keys")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        table.to_parquet(path, index=False)
    else:
        table.to_csv(path, index=False, float_format="%.12g")


# ------------------------------------------------------------------ BigQuery (step 6)
# Optional copy of the local tables. The local files stay the main source: the
# project and the app work without BigQuery.
#
# BigQuery sandbox (free, no card) limits respected here:
#   - no INSERT / UPDATE / DELETE / MERGE and no streaming: tables are only LOADED
#     with load_table_from_dataframe; a month already present is skipped, not rewritten;
#   - tables and partitions expire after 60 days: NO partitioning by accident date
#     (2024 partitions would already be expired at load time);
#   - 10 GB of storage in total (these tables use a few tens of MB).
# Login is done by the user, outside the code:  gcloud auth application-default login
# No key file is used or stored in the repository.

BQ_TABLES = {"predictions": "month", "outcomes": "month", "monitoring_metrics": "batch_month"}
# Statuses depend on the alert rules, and a loaded month is never rewritten. So each
# version of the rules has its own table. The table without a suffix holds rules v1.
BQ_NAMES = {"monitoring_metrics": f"monitoring_metrics_{RULES_VERSION}"}
DATE_COLUMNS = {"predictions": ["predicted_at"], "outcomes": ["accident_date", "outcome_known_at"],
                "monitoring_metrics": ["available_at"]}


def for_bigquery(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """Same rows, with real DATE columns."""
    out = table.copy()
    for col in DATE_COLUMNS[name]:
        out[col] = pd.to_datetime(out[col]).dt.date
    return out


def bq_table_id(dataset_id: str, name: str) -> str:
    return f"{dataset_id}.{BQ_NAMES.get(name, name)}"


def bq_client(project: str):
    from google.cloud import bigquery   # imported only when BigQuery is used
    return bigquery.Client(project=project)


def bq_existing_batches(client, table_id: str, batch_col: str) -> set:
    from google.api_core.exceptions import NotFound
    try:
        client.get_table(table_id)
    except NotFound:
        return set()
    rows = client.query(f"SELECT DISTINCT {batch_col} AS b FROM `{table_id}`").result()
    return {str(r.b) for r in rows}


def bq_load_new_batches(client, dataset_id: str, name: str) -> dict:
    """Load the batches (months) not yet in BigQuery. Never rewrites a batch."""
    from google.cloud import bigquery
    batch_col = BQ_TABLES[name]
    table_id = bq_table_id(dataset_id, name)
    local = read(name)
    present = bq_existing_batches(client, table_id, batch_col)
    new = local[~local[batch_col].astype(str).isin(present)]
    if not new.empty:
        job = client.load_table_from_dataframe(
            for_bigquery(name, new), table_id,
            job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND"))
        job.result()
    in_bigquery = client.get_table(table_id).num_rows
    if in_bigquery != len(local):
        raise RuntimeError(f"{table_id}: {in_bigquery} rows in BigQuery, {len(local)} locally")
    return {"table": table_id.split(".")[-1], "rows_in_bigquery": in_bigquery, "already_there": len(present), "loaded_batches": new[batch_col].nunique(),
            "loaded_rows": len(new)}
