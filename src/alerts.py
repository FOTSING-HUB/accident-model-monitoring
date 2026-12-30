"""Alert rules, version 2: few indicators decide, the others explain.

Statuses of ONE indicator (unchanged since v1, thresholds fixed on 2023):
  green   within 2 sd of 2023 / PSI < 0.10 / quality within limits
  orange  beyond 2 sd, or PSI 0.10-0.25, or quality above the orange limit
  red     beyond 3 sd in the bad direction, or PSI > 0.25, or > 5% unseen values,
          or a schema problem

Role of each indicator (v2, see src/config.py):
  alert       quality checks, PSI of the score, global PR-AUC / ROC-AUC / recall.
              The month's status is the worst of these. "Orange 2 months in a
              row, same side, bad direction" -> red applies to them only.
  diagnostic  every other indicator. Shown, used to explain, never colours the
              month. Enters the watch list after WATCH_MONTHS months in a row out
              of its band, on the same side, in the bad direction.

One alert per monthly batch, listing all its causes.
"""
import pandas as pd

from src.config import (ALERT_DRIFT_METRICS, ALERT_PERFORMANCE_METRICS, RULES_VERSION,
                        WATCH_MONTHS)

ORDER = {"green": 0, "orange": 1, "red": 2}
ALERT_COLUMNS = ["batch_month", "alert_date", "rules_version", "status", "n_causes", "causes",
                 "suspect_variables", "watch_list", "action"]
WATCH_COLUMNS = ["batch_month", "measured_month", "check", "metric", "segment", "since_month",
                 "values", "band", "direction"]

# Most urgent first: the action of the most urgent cause is the one proposed.
ACTIONS = [
    (("quality", "schema"), "Stop: the data feed changed format. Fix the input before trusting this month's scores."),
    (("quality", "unseen_share"), "Check the coding of the column with the data provider (format change?) before trusting this month's scores."),
    (("quality", "missing_share"), "Find out why the column is missing more often (form, export, sensor) before trusting this month's scores."),
    (("performance", None), "Review the model with the team: look at the suspect variables and the watch list; consider retraining (not automatic)."),
    (("drift", "psi_score"), "The score distribution moved: check the suspect variables; check performance when the outcomes arrive."),
]
# A model-quality indicator ABOVE its band (e.g. recall higher than usual) stays orange,
# as the plan's rule says "beyond 2 sd", but it is not a drop: a sudden gain can hide
# missing outcomes or a change in the data, so it calls for a check, not a retraining.
BETTER_THAN_USUAL = ("Better than usual: check that this month's outcomes are complete and that the "
                     "data did not change (suspect variables) before trusting the gain. No retraining needed.")


def level(row) -> str:
    """'alert' or 'diagnostic' for one indicator row."""
    if row["check"] == "quality":
        return "alert"
    if row["check"] == "drift":
        return "alert" if row["metric"] in ALERT_DRIFT_METRICS else "diagnostic"
    if row["check"] == "performance":
        return "alert" if (row["segment"] == "all" and row["metric"] in ALERT_PERFORMANCE_METRICS) else "diagnostic"
    raise ValueError(row["check"])


def with_level(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["level"] = [level(r) for _, r in rows.iterrows()] if len(rows) else []
    rows["rules_version"] = RULES_VERSION
    return rows


def side(row) -> str:
    """Which way a value left its band: 'low', 'high' or '' (inside)."""
    if pd.notna(row["lower"]) and row["value"] < row["lower"]:
        return "low"
    if pd.notna(row["upper"]) and row["value"] > row["upper"]:
        return "high"
    return ""


def counts_as_problem(row) -> bool:
    """A deviation in the GOOD direction (e.g. PR-AUC above its band) is not a problem."""
    if row["check"] != "performance":
        return True
    from src.performance import BAD_DIRECTION
    bad = BAD_DIRECTION[row["metric"]]
    return bad is None or (bad == "down" and side(row) == "low")


def escalate_persistent(rows: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    """Alert-level indicator orange this month AND orange or red last month, on the
    same side, in the bad direction -> red. Diagnostic indicators are never escalated."""
    rows = rows.copy()
    if previous.empty or rows.empty:
        return rows
    prev = {(r["check"], r["metric"], r["segment"]): r for _, r in previous.iterrows()}
    for i, r in rows.iterrows():
        if level(r) != "alert":
            continue
        last = prev.get((r["check"], r["metric"], r["segment"]))
        if (r["status"] == "orange" and last is not None and last["status"] in ("orange", "red")
                and side(r) == side(last) and counts_as_problem(r)):
            rows.loc[i, "status"] = "red"
            rows.loc[i, "reason"] = f"{r['reason']}; orange 2 months in a row"
    return rows


def watch_list(history: pd.DataFrame, batch_month: str, measured_months) -> pd.DataFrame:
    """Diagnostic performance indicators out of their band WATCH_MONTHS months in a row.

    history: all performance rows known so far (with the new ones).
    measured_months: months whose performance was computed in this batch.
    """
    perf = history[(history["check"] == "performance")].copy()
    if perf.empty:
        return pd.DataFrame(columns=WATCH_COLUMNS)
    perf = perf[[level(r) == "diagnostic" for _, r in perf.iterrows()]]
    months = sorted(history["measured_month"].unique())
    out = []
    for measured in measured_months:
        if measured not in months or months.index(measured) + 1 < WATCH_MONTHS:
            continue
        window = months[months.index(measured) - WATCH_MONTHS + 1: months.index(measured) + 1]
        part = perf[perf["measured_month"].isin(window)]
        for (metric, segment), g in part.groupby(["metric", "segment"]):
            if len(g) < WATCH_MONTHS:
                continue
            g = g.sort_values("measured_month")
            sides = {side(r) for _, r in g.iterrows()}
            if len(sides) != 1 or "" in sides or not all(counts_as_problem(r) for _, r in g.iterrows()):
                continue
            first = g.iloc[0]
            out.append(dict(batch_month=batch_month, measured_month=measured, check="performance",
                            metric=metric, segment=segment, since_month=first["measured_month"],
                            values=" / ".join(f"{v:.3f}" for v in g["value"]),
                            band=f"{first['lower']:.3f} - {first['upper']:.3f}", direction=sides.pop()))
    return pd.DataFrame(out, columns=WATCH_COLUMNS)


def suspects(drift: pd.DataFrame, n: int = 3) -> str:
    """The input variables with the highest PSI (score excluded)."""
    if drift.empty:
        return ""
    top = drift[drift["metric"] == "psi"].nlargest(n, "value")
    return ", ".join(f"{r.segment} (PSI {r.value:.2f})" for r in top.itertuples())


def _action(causes: pd.DataFrame) -> str:
    """Action of the most urgent real problem; the 'better than usual' check only if
    every cause is a gain."""
    problems = causes[[counts_as_problem(r) for _, r in causes.iterrows()]]
    for (check, metric), text in ACTIONS:
        hit = problems[(problems["check"] == check) & ((problems["metric"] == metric) if metric else True)]
        if len(hit):
            return text
    return BETTER_THAN_USUAL if len(causes) else ""


def _describe(r) -> str:
    gain = "" if counts_as_problem(r._asdict()) else ", above its band: better than usual"
    return (f"{r.status.upper()} {r.check} {r.metric} [{r.segment}] of {r.measured_month} = "
            f"{r.value:.3f} ({r.reason}{gain})")


def batch_alert(rows: pd.DataFrame, batch_month: str, alert_date: str, drift_by_month: dict,
                watch: pd.DataFrame) -> pd.DataFrame:
    """ONE alert for the batch if an alert-level indicator is not green, else no row."""
    causes = rows[(rows["level"] == "alert") & (rows["status"] != "green")]
    if causes.empty:
        return pd.DataFrame(columns=ALERT_COLUMNS)
    causes = causes.assign(_rank=causes["status"].map(ORDER)).sort_values("_rank", ascending=False)
    text = "; ".join(_describe(r) for r in causes.itertuples(index=False))
    months = sorted(causes["measured_month"].unique())
    sus = " | ".join(f"{m}: {suspects(drift_by_month.get(m, pd.DataFrame()))}" for m in months
                     if len(drift_by_month.get(m, pd.DataFrame())))
    watching = "; ".join(f"{r.segment} {r.metric} {r.direction} since {r.since_month}" for r in watch.itertuples())
    return pd.DataFrame([dict(batch_month=batch_month, alert_date=alert_date, rules_version=RULES_VERSION,
                              status=max(causes["status"], key=ORDER.get), n_causes=len(causes),
                              causes=text, suspect_variables=sus, watch_list=watching,
                              action=_action(causes))], columns=ALERT_COLUMNS)
