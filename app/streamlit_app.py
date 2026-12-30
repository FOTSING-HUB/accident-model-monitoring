"""Monitoring app for the road-accident severity model.

Run (PowerShell, from the repo root):   streamlit run app/streamlit_app.py

Reads ONLY the CSV/JSON files of results/. It trains nothing, recomputes no
model and holds no credential, so it keeps working after the BigQuery sandbox
tables expire. Every number on screen comes from those files.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import (ALERT_PERFORMANCE_METRICS, OUTCOME_DELAY_DAYS,  # noqa: E402  (pathlib only)
                        PRODUCTION_YEARS, PSI_STRONG, PSI_WATCH, REFERENCE_YEAR, SD_ORANGE,
                        SD_RED, TRAIN_YEARS, WATCH_MONTHS)

RESULTS = ROOT / "results"
PRODUCTION = f"{PRODUCTION_YEARS[0]}-{PRODUCTION_YEARS[-1]}"
TOP_N = 12   # number of bars on the Drift page (display choice)

# ------------------------------------------------------------------ look and words
# Status colours are reserved for status and always come with an icon and a word.
STATUS = {
    "green": ("✅", "OK", "#0aac23"),
    "orange": ("⚠️", "Watch", "#fbb315"),
    "red": ("⛔", "Alert", "#dc3c3d"),
    "pending": ("⏳", "Pending", "#9c9c9c"),
}
SERIES = "#257de0"        # categorical slot 1: the production months
REFERENCE_INK = "#666666"  # reference year, secondary text ink
BAND_FILL = "rgba(102, 102, 102, 0.12)"

METRIC_NAMES = {
    "pr_auc": "PR-AUC (ranks serious cases first)",
    "roc_auc": "ROC-AUC (separates serious from other cases)",
    "recall": "Recall (share of serious cases found)",
    "precision": "Precision (share of flagged people really serious)",
    "flagged_share": "Flagged share (people flagged by the model)",
    "ksi_rate": "KSI rate (real share of killed or seriously injured)",
}
PLAIN = {
    "pr_auc": "the model ranks serious cases less well",
    "roc_auc": "the model separates serious cases less well",
    "recall": "the model finds a different share of the serious cases",
    "missing_share": "more missing values than usual in",
    "unseen_share": "values never seen in training in",
    "schema": "a column is missing or has the wrong type:",
    "psi_score": "the distribution of the model score moved",
}
GOOD_IS_UP = {"pr_auc", "roc_auc", "recall", "precision"}


def label(status: str) -> str:
    icon, word, _ = STATUS.get(status, STATUS["pending"])
    return f"{icon} {word}"


def month_name(month: str) -> str:
    return pd.Period(month, freq="M").strftime("%B %Y")


def badge(status: str, text: str = "") -> None:
    icon, word, colour = STATUS.get(status, STATUS["pending"])
    st.markdown(
        f"<div style='border-left: 6px solid {colour}; padding: 0.4rem 0.8rem; "
        f"margin: 0.2rem 0 0.8rem 0;'><b>{icon} {word}</b>{' — ' + text if text else ''}</div>",
        unsafe_allow_html=True)


# ------------------------------------------------------------------ data
def load() -> dict:
    """The result files. Read again as soon as one of them changes on disk (no restart)."""
    stamp = tuple(sorted((str(f.relative_to(RESULTS)), f.stat().st_mtime_ns)
                         for f in RESULTS.rglob("*") if f.suffix in (".csv", ".json")))
    return _read_files(str(RESULTS), stamp)


@st.cache_data(max_entries=2, show_spinner=False)
def _read_files(folder: str, stamp: tuple) -> dict:
    results = Path(folder)
    read = lambda p, **kw: pd.read_csv(results / p, **kw)
    data = {
        "status": read("monthly_status.csv"),
        "metrics": read("monitoring_metrics.csv", dtype={"segment": str}),
        "alerts": read("alerts.csv").fillna(""),
        "watch": read("watchlist.csv"),
        "rules": read("rules_comparison.csv"),
        "yearly": read("model_yearly_performance.csv"),
        "ref_monthly": read("reference/reference_monthly.csv", dtype={"segment": str}),
        "limits": read("reference/reference_limits.csv", dtype={"segment": str}),
        "incidents": read("incidents/incident_summary.csv").fillna(""),
        "card": json.loads((results / "model_card.json").read_text(encoding="utf-8")),
    }
    return data


def chart_layout(fig: go.Figure, title: str, y_title: str, height: int = 360) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=height,
                      margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
                      yaxis_title=y_title, xaxis_title=None)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


# ------------------------------------------------------------------ pages
def page_overview() -> None:
    d = load()
    status, metrics = d["status"], d["metrics"]
    st.title("Is the model still reliable?")
    st.caption(f"Simulated production: one batch a month, {PRODUCTION}. The model was trained on "
               f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]} and frozen; {REFERENCE_YEAR} defines what is normal.")

    month = st.selectbox("Month", status["month"], index=len(status) - 1, format_func=month_name)
    row = status.set_index("month").loc[month]
    badge(row["overall_status"], f"overall status of {month_name(month)}")

    causes = metrics[(metrics["measured_month"] == month) & (metrics["level"] == "alert")
                     & (metrics["status"] != "green")]
    data_causes = causes[causes["check"] != "performance"]
    perf_causes = causes[causes["check"] == "performance"]

    def describe(r) -> str:
        what = PLAIN.get(r["metric"], r["metric"])
        if r["metric"] in ("missing_share", "unseen_share", "schema"):
            return f"{what} `{r['segment']}`"
        if r["check"] == "performance" and r["metric"] in GOOD_IS_UP and r["value"] > r["upper"]:
            return f"{METRIC_NAMES[r['metric']].split(' (')[0]} is higher than usual (check the outcomes are complete)"
        return what

    data_text = ("the incoming data passed every check" if data_causes.empty else
                 "the incoming data needs a look: " + "; ".join(describe(r) for _, r in data_causes.iterrows()))
    if row["performance_status"] == "pending":
        perf_text = (f"its performance is not known yet: real outcomes arrive about {OUTCOME_DELAY_DAYS} days "
                     f"after the accident (simulation assumption)")
    elif perf_causes.empty:
        perf_text = f"the model performed within its normal {REFERENCE_YEAR} range"
    else:
        perf_text = "the model performed outside its normal range: " + "; ".join(
            describe(r) for _, r in perf_causes.iterrows())
    st.markdown(f"**In plain words.** In {month_name(month)}, {data_text}, and {perf_text}.")

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Data checks**  \n{label(row['data_status'])}")
    c2.markdown(f"**Model performance**  \n{label(row['performance_status'])}")
    c3.markdown(f"**Road-user groups on the watch list**  \n{int(row['watch_list_entries'])}")

    if row["performance_status"] != "pending":
        lim = d["limits"][d["limits"]["segment"] == "all"].set_index("metric")
        cols = st.columns(4)
        for col, metric in zip(cols, ["pr_auc", "ksi_rate", "roc_auc", "recall"]):
            ref = lim.loc[metric, "ref_mean"]
            col.metric(METRIC_NAMES[metric].split(" (")[0], f"{row[metric]:.3f}",
                       delta=f"{row[metric] - ref:+.3f} vs {REFERENCE_YEAR}",
                       delta_color="normal" if metric in GOOD_IS_UP else "off")
        st.caption("PR-AUC depends on the KSI rate (a random model scores the KSI rate), "
                   "so the two are always shown together.")

    st.subheader("All months")
    table = status.assign(
        Month=status["month"].map(month_name),
        Data=status["data_status"].map(label),
        Performance=status["performance_status"].map(label),
        Overall=status["overall_status"].map(label),
    )[["Month", "Data", "Performance", "Overall"]]
    st.dataframe(table, hide_index=True, width="stretch", height=320)


def page_performance() -> None:
    d = load()
    st.title("Performance")
    st.caption(f"Computed once the real outcomes are known (about {OUTCOME_DELAY_DAYS} days after the accident). "
               f"Grey band: {REFERENCE_YEAR} mean ± {SD_ORANGE:g} standard deviations. Dashed line: red limit ({SD_RED:g} sd).")
    limits = d["limits"]
    segments = ["all"] + sorted(s for s in limits["segment"].unique() if s != "all")
    c1, c2 = st.columns(2)
    metric = c1.selectbox("Indicator", list(METRIC_NAMES), format_func=lambda m: METRIC_NAMES[m])
    segment = c2.selectbox("Road users", segments, format_func=lambda s: "Everyone" if s == "all" else s)

    is_alert = segment == "all" and metric in ALERT_PERFORMANCE_METRICS
    st.info("This indicator can raise an alert." if is_alert else
            "Diagnostic indicator: shown to explain alerts, it never colours a month. "
            f"It enters the watch list after {WATCH_MONTHS} months in a row out of its band, on the bad side.")

    def series(metric_name: str):
        ref = d["ref_monthly"]
        ref = ref[(ref["metric"] == metric_name) & (ref["segment"] == segment)].sort_values("month")
        prod = d["metrics"][(d["metrics"]["check"] == "performance") & (d["metrics"]["metric"] == metric_name)
                            & (d["metrics"]["segment"] == segment)].sort_values("measured_month")
        lim = limits[(limits["metric"] == metric_name) & (limits["segment"] == segment)]
        return ref, prod, (lim.iloc[0] if len(lim) else None)

    def figure(metric_name: str):
        ref, prod, lim = series(metric_name)
        fig = go.Figure()
        if lim is not None and len(prod):
            x = list(prod["measured_month"])
            fig.add_trace(go.Scatter(x=x + x[::-1], y=[lim["upper"]] * len(x) + [lim["lower"]] * len(x),
                                     fill="toself", fillcolor=BAND_FILL, line=dict(width=0),
                                     hoverinfo="skip", name=f"normal band ({REFERENCE_YEAR})"))
            down = metric_name in GOOD_IS_UP
            red = lim["ref_mean"] - SD_RED * lim["ref_sd"]
            fig.add_trace(go.Scatter(x=x, y=[red] * len(x), mode="lines", name="red limit",
                                     line=dict(color=STATUS["red"][2], width=1.5, dash="dash"),
                                     hovertemplate="red limit %{y:.3f}<extra></extra>"))
            if not down:
                fig.add_trace(go.Scatter(x=x, y=[lim["ref_mean"] + SD_RED * lim["ref_sd"]] * len(x), mode="lines",
                                         showlegend=False, line=dict(color=STATUS["red"][2], width=1.5, dash="dash"),
                                         hovertemplate="red limit %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=ref["month"], y=ref["value"], mode="lines+markers", name=f"{REFERENCE_YEAR} (reference)",
                                 line=dict(color=REFERENCE_INK, width=2), marker=dict(size=8),
                                 hovertemplate="%{y:.3f}<extra>reference</extra>"))
        if len(prod):
            symbols = prod["status"].map({"green": "circle", "orange": "triangle-up", "red": "x"})
            fig.add_trace(go.Scatter(
                x=prod["measured_month"], y=prod["value"], mode="lines+markers", name=f"{PRODUCTION} (production)",
                line=dict(color=SERIES, width=2), marker=dict(size=9, symbol=symbols, color=SERIES,
                                                               line=dict(width=2, color="white")),
                customdata=prod["status"].map(label),
                hovertemplate="%{y:.3f} · %{customdata}<extra>production</extra>"))
        return chart_layout(fig, METRIC_NAMES[metric_name], metric_name)

    st.plotly_chart(figure(metric), width="stretch", theme="streamlit")
    st.caption("Markers: ● OK · ▲ Watch · ✕ Alert (status is also written in the tooltip).")
    if metric == "pr_auc":
        st.plotly_chart(figure("ksi_rate"), width="stretch", theme="streamlit")

    with st.expander("Data table"):
        _, prod, _ = series(metric)
        st.dataframe(prod[["measured_month", "value", "lower", "upper", "status", "level", "reason"]]
                     .assign(status=prod["status"].map(label)), hide_index=True, width="stretch")
    with st.expander("Whole years"):
        st.dataframe(d["yearly"], hide_index=True, width="stretch")


def page_drift() -> None:
    d = load()
    st.title("Drift: which inputs changed?")
    st.caption(f"PSI compares each month with the same month of {REFERENCE_YEAR} (seasons). "
               f"Below {PSI_WATCH}: stable; {PSI_WATCH}-{PSI_STRONG}: watch; above {PSI_STRONG}: strong change. "
               "Only the PSI of the model score can raise an alert; input variables explain it.")
    drift = d["metrics"][d["metrics"]["check"] == "drift"]
    months = sorted(drift["measured_month"].unique())
    month = st.selectbox("Month", months, index=len(months) - 1, format_func=month_name)
    part = drift[drift["measured_month"] == month]
    score = part[part["metric"] == "psi_score"]
    if len(score):
        badge(score["status"].iloc[0], f"PSI of the model score: {score['value'].iloc[0]:.3f}")

    top = part[part["metric"] == "psi"].nlargest(TOP_N, "value").sort_values("value")
    fig = go.Figure(go.Bar(x=top["value"], y=top["segment"], orientation="h", marker_color=SERIES,
                           marker_line=dict(width=0), customdata=top["status"].map(label),
                           text=[f"{v:.2f}" for v in top["value"]], textposition="outside",
                           hovertemplate="%{y}: PSI %{x:.3f} · %{customdata}<extra></extra>"))
    for x, name in ((PSI_WATCH, "watch"), (PSI_STRONG, "strong")):
        fig.add_vline(x=x, line_dash="dash", line_color=REFERENCE_INK, line_width=1,
                      annotation_text=f"{name} {x}", annotation_position="top")
    fig.update_layout(hovermode="closest", showlegend=False)
    st.plotly_chart(chart_layout(fig, f"Top {TOP_N} input variables, {month_name(month)}", "", 420),
                    width="stretch", theme="streamlit")

    st.subheader("Over time")
    psi = drift[drift["metric"].isin(["psi", "psi_score"])]
    keep = psi.groupby("segment")["value"].max()
    keep = sorted(keep[keep >= PSI_WATCH].index) + ["score"]
    heat = psi[psi["segment"].isin(keep)].pivot_table(index="segment", columns="measured_month", values="value")
    fig = go.Figure(go.Heatmap(z=heat.values, x=heat.columns, y=heat.index, zmin=0, zmax=max(PSI_STRONG, heat.values.max()),
                               colorscale=[[0, "#cce3fd"], [0.5, "#338ced"], [1, "#0e3d7e"]],
                               xgap=2, ygap=2, colorbar=dict(title="PSI"),
                               hovertemplate="%{y} · %{x}: PSI %{z:.3f}<extra></extra>"))
    fig.update_layout(hovermode="closest")
    st.plotly_chart(chart_layout(fig, "Variables that reached the watch level at least once, plus the score",
                                 "", 300), width="stretch", theme="streamlit")
    with st.expander("Data table"):
        st.dataframe(part[["segment", "metric", "value", "status", "level"]].assign(status=part["status"].map(label))
                     .sort_values("value", ascending=False), hide_index=True, width="stretch")


def page_alerts() -> None:
    d = load()
    st.title("Alerts")
    st.caption("One alert per monthly batch at most. A batch runs at the end of its month and reports the data "
               "of that month and the performance of the months whose outcomes just became known.")
    alerts = d["alerts"]
    if alerts.empty:
        st.success("No alert.")
    for r in alerts.sort_values("batch_month", ascending=False).itertuples():
        with st.expander(f"{label(r.status)} · batch {month_name(r.batch_month)} · {r.n_causes} cause(s)"):
            st.markdown(f"**Recommended action.** {r.action}")
            st.markdown("**Causes**")
            for cause in r.causes.split("; "):
                st.markdown(f"- {cause}")
            if r.suspect_variables:
                st.markdown(f"**Suspect variables** (highest PSI): {r.suspect_variables}")
            if r.watch_list:
                st.markdown(f"**Watch list**: {r.watch_list}")
            st.caption(f"Alert date: {r.alert_date} · rules {r.rules_version}")

    st.subheader("Watch list")
    st.caption(f"Road-user indicators out of their band {WATCH_MONTHS} months in a row, on the bad side. "
               "A slow trend to follow, not an emergency.")
    st.dataframe(d["watch"], hide_index=True, width="stretch")

    st.subheader("Why so few alerts? Rules v1 against v2")
    rules = d["rules"].set_index("rules_version")
    done = d["status"].loc[d["status"]["performance_status"] != "pending", "month"]
    per_month = int(d["metrics"][d["metrics"]["measured_month"].isin(done)].groupby("measured_month").size().median())
    v1, v2 = rules.loc["v1"], rules.loc["v2"]
    st.markdown(f"v1 coloured a month with the worst of about {per_month} indicators: {v1['red_months']:.0f} of "
                f"{v1['months_with_outcomes']:.0f} months were red, so alerts stopped meaning anything. v2 keeps every "
                f"indicator and every threshold, but only data checks, the score PSI and the global PR-AUC, ROC-AUC "
                f"and recall can raise an alert: {v2['red_months']:.0f} red months.")
    st.dataframe(d["rules"], hide_index=True, width="stretch")


def move(change: float) -> str:
    """'went up (+0.0211)', 'went down (-0.0045)' or 'did not move'."""
    if abs(change) < 0.00005:
        return "did not move"
    return f"went {'up' if change > 0 else 'down'} ({change:+.4f})"


# The conclusions below are chosen from the statuses in the file, not typed once for all.
def explain_format(r, healthy) -> str:
    text = (f"**Format change** (month coded with a leading zero): {r['unseen_mois']:.0%} of the values of `mois` "
            f"were never seen in training. ")
    if r["quality_status"] == "green":
        return text + f"The data checks did **not detect** it, and PR-AUC {move(r['pr_auc_change'])}."
    return text + (f"**Detected** by the data checks ({label(r['quality_status'])}). Without them the model would "
                   f"have gone on scoring silently: PR-AUC {move(r['pr_auc_change'])}.")


def explain_missing(r, healthy) -> str:
    seen, drifted = r["quality_status"] != "green", r["psi_vma"] >= PSI_WATCH
    text = (f"**Broken field** (`vma` emptied at random): missing values go from {healthy['missing_vma']:.1%} to "
            f"{r['missing_vma']:.1%}. Missing-value check: **{'detected' if seen else 'not detected'}**. "
            f"PSI of `vma`: {r['psi_vma']:.3f}, **{'detected' if drifted else 'not detected'}**.")
    if seen and not drifted:
        text += " The PSI only compares the values that are present, so both checks are needed."
    return text


def explain_population(r, healthy) -> str:
    psi = r["psi_road_user"]
    drifted = psi >= PSI_WATCH
    text = (f"**Different population** (more motorcyclists: from {healthy['road_user_motorcycle_share']:.1%} to "
            f"{r['road_user_motorcycle_share']:.1%} of people): PSI of road-user type {psi:.3f}, "
            f"{'at or above' if drifted else 'below'} the {PSI_WATCH} watch level, so "
            f"**{'detected' if drifted else 'not detected'}**. PR-AUC {move(r['pr_auc_change'])} while the KSI rate "
            f"moved from {healthy['ksi_rate']:.3f} to {r['ksi_rate']:.3f}.")
    if r["pr_auc_change"] > 0 and r["ksi_rate"] > healthy["ksi_rate"]:
        text += " A better PR-AUC is not always a better model: it rises with the KSI rate."
    return text


def page_incidents() -> None:
    d = load()
    st.title("Incident replay")
    st.warning("SIMULATED incidents. A copy of a healthy month was damaged on purpose to test the monitoring. "
               "These rows are never mixed with the real results.", icon="🧪")
    inc = d["incidents"]
    yes_no = lambda b: "Yes" if str(b) == "True" else "No"
    table = pd.DataFrame({
        "Incident": inc["incident"],
        "Expected reaction": inc["expected"],
        "Data checks": inc["quality_status"].map(label),
        "Drift": inc["drift_status"].map(label),
        "Detected before outcomes": inc["detected_before_outcomes"].map(yes_no),
        "PR-AUC change": inc["pr_auc_change"].map(lambda v: f"{v:+.4f}"),
        "Recall change": inc["recall_change"].map(lambda v: f"{v:+.4f}"),
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Copied month: {month_name(inc['month_copied'].iloc[0])}.")

    st.subheader("What each incident shows")
    by = inc.set_index("incident")
    healthy = by.loc["none (healthy month)"]
    for name, sentence in (("format_change", explain_format), ("vma_missing", explain_missing),
                           ("more_motorbikes", explain_population)):
        if name in by.index:
            st.markdown(sentence(by.loc[name], healthy))


def sidebar() -> None:
    card = load()["card"]
    with st.sidebar:
        st.markdown("**Model**")
        st.markdown(f"{card['model_version']} · trained on {card['training_period']}  \n"
                    f"decision threshold {card['threshold']:.4f}")
        st.markdown("**Assumptions**")
        st.markdown(f"Production is simulated from historical data. Outcomes are known "
                    f"{OUTCOME_DELAY_DAYS} days after the accident (assumption). The model helps rank "
                    f"situations; it does not judge a person.")
        st.caption("Data: ONISR, data.gouv.fr, Licence Ouverte 2.0. Data preparation and model settings: "
                   "ESILV team (Sharan Raj Janakiraman, Xinyu Zhu, Song Haoyu, Dan Fotsing). "
                   "Monitoring: Dan Fotsing.")


def main() -> None:
    st.set_page_config(page_title="Accident model monitoring", page_icon="🛣️", layout="wide")
    sidebar()
    pages = [
        st.Page(page_overview, title="Overview", url_path="overview", default=True),
        st.Page(page_performance, title="Performance", url_path="performance"),
        st.Page(page_drift, title="Drift", url_path="drift"),
        st.Page(page_alerts, title="Alerts", url_path="alerts"),
        st.Page(page_incidents, title="Incident replay", url_path="incidents"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
