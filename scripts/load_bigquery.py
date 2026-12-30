"""Step 6: copy the monitoring tables to BigQuery and check SQL = Python.

Before the first run (done by you, once):
  1. Create a Google Cloud project with the free BigQuery sandbox (no card).
  2. Install the Google Cloud CLI, then log in:  gcloud auth application-default login

Usage (PowerShell, from the repo root):
  python scripts/load_bigquery.py --local-check          # no Google account: same SQL on SQLite
  python scripts/load_bigquery.py --project MY_PROJECT   # load to BigQuery, then compare

Loading twice adds nothing: months already in BigQuery are skipped (the sandbox
forbids UPDATE / DELETE, so nothing is ever rewritten).

Outputs:
  results/sql_vs_python_<engine>.csv   SQL value, Python value and difference per month and indicator
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import storage  # noqa: E402
from src.batch import PRODUCTION_MONTHS, month_end  # noqa: E402
from src.config import RESULTS_DIR, ROOT  # noqa: E402

SQL_DIR = ROOT / "sql"
INDICATORS = ["ksi_rate", "flagged_share", "recall", "precision"]
AS_OF = month_end(PRODUCTION_MONTHS[-1]).date().isoformat()   # end of the replay
TOLERANCE = 1e-9


def sql(name: str, **tables) -> str:
    return (SQL_DIR / name).read_text(encoding="utf-8").format(as_of=AS_OF, **tables)


def python_values() -> pd.DataFrame:
    m = storage.read("monitoring_metrics")
    m = m[(m["check"] == "performance") & (m["segment"] == "all") & m["metric"].isin(INDICATORS)]
    return m.rename(columns={"measured_month": "month"})[["month", "metric", "value"]]


def compare(sql_result: pd.DataFrame, engine: str) -> pd.DataFrame:
    long = sql_result.melt(id_vars=["month", "people"], value_vars=INDICATORS,
                           var_name="metric", value_name="sql_value")
    both = long.merge(python_values().rename(columns={"value": "python_value"}),
                      on=["month", "metric"], how="outer", indicator=True)
    both["abs_difference"] = (both["sql_value"] - both["python_value"]).abs()
    both.insert(0, "engine", engine)
    both.to_csv(RESULTS_DIR / f"sql_vs_python_{engine}.csv", index=False, float_format="%.12g")
    only_one_side = (both["_merge"] != "both").sum()
    worst = both["abs_difference"].max()
    print(f"\n{engine}: {both['month'].nunique()} months x {len(INDICATORS)} indicators, "
          f"max |SQL - Python| = {worst:.2e}, rows on one side only = {only_one_side}")
    print(both.pivot(index="month", columns="metric", values="sql_value").round(4).head(4).to_string())
    if only_one_side or not worst <= TOLERANCE:
        raise SystemExit("SQL and Python differ")
    print("SQL = Python")
    return both


def local_check() -> None:
    """Run the same SQL file on SQLite, in memory, from the local tables."""
    con = sqlite3.connect(":memory:")
    for name in ("predictions", "outcomes"):
        table = storage.read(name).copy()
        for col in storage.DATE_COLUMNS[name]:
            table[col] = pd.to_datetime(table[col]).dt.strftime("%Y-%m-%d")
        table.to_sql(name, con, index=False)
    result = pd.read_sql(sql("monthly_indicators.sql", predictions="predictions", outcomes="outcomes"), con)
    compare(result, "sqlite_local")


def bigquery(project: str, dataset: str, location: str) -> None:
    from google.cloud import bigquery as bq
    client = storage.bq_client(project)
    dataset_id = f"{project}.{dataset}"
    ds = bq.Dataset(dataset_id)
    ds.location = location
    client.create_dataset(ds, exists_ok=True)
    for name in storage.BQ_TABLES:
        print(storage.bq_load_new_batches(client, dataset_id, name))
    query = sql("monthly_indicators.sql", predictions=f"`{dataset_id}.predictions`",
                outcomes=f"`{dataset_id}.outcomes`")
    result = client.query(query).to_dataframe()
    compare(result, "bigquery")
    alerts = client.query(sql("alerts_by_month.sql",
                              monitoring_metrics=f"`{storage.bq_table_id(dataset_id, 'monitoring_metrics')}`")).to_dataframe()
    print("\nalert-level indicators, orange / red per month (BigQuery):")
    print(alerts.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", help="your Google Cloud project id")
    parser.add_argument("--dataset", default="accident_monitoring")
    parser.add_argument("--location", default="EU")
    parser.add_argument("--local-check", action="store_true", help="run the SQL on SQLite, no Google account")
    args = parser.parse_args()
    if args.local_check:
        local_check()
    elif args.project:
        bigquery(args.project, args.dataset, args.location)
    else:
        parser.error("give --project MY_PROJECT or --local-check")


if __name__ == "__main__":
    main()
