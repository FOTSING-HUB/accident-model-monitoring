"""Every number of the README comes from results/ or from src/config.py."""
import re
from pathlib import Path

import pandas as pd

from src import config

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / name)


def expected_sentences() -> list[str]:
    years = read("model_yearly_performance.csv").set_index("period")
    rules = read("rules_comparison.csv").set_index("rules_version").drop(
        columns="chance_of_a_signal_in_a_healthy_month").astype(int)
    status = read("monthly_status.csv").set_index("month")
    metrics = read("monitoring_metrics.csv")
    inc = read("incidents/incident_summary.csv").set_index("incident")
    checks = read("data_checks.csv").set_index("check")["observed"]
    sql = read("sql_vs_python_bigquery.csv")
    v1, v2 = rules.loc["v1"], rules.loc["v2"]

    psi = metrics[(metrics["check"] == "drift") & (metrics["metric"] == "psi")].groupby("segment")["value"].max()
    score = metrics.loc[metrics["metric"] == "psi_score", "value"].max()
    red = status[status["overall_status"] == "red"]
    detected = inc["detected_before_outcomes"].drop("none (healthy month)")

    # Facts behind the words
    assert list(red.index) == ["2025-07", "2025-08"]
    assert set(psi[psi > config.PSI_WATCH].index) == {"surf", "atm"}
    assert 0 < score < 0.01
    assert psi.max() == psi["surf"]
    assert metrics.query("check == 'drift' and measured_month in ['2025-07', '2025-08']")["status"].eq("green").all()
    assert detected.to_dict() == {"format_change": True, "vma_missing": True, "more_motorbikes": False}
    assert len(detected) == 3 and detected.sum() == 2
    assert sql["abs_difference"].max() < 1e-9 and (sql["_merge"] == "both").all()

    rows = [f"| {y} | {role} | {years.pr_auc[y]:.3f} | {years.roc_auc[y]:.3f} | {years.recall[y]:.3f} | {years.ksi_rate[y]:.1%} |"
            for y, role in (("2023", "reference"), ("2024", "simulated production"), ("2025", "simulated production"))]
    return rows + [
        f"Of the {v2.months_with_outcomes} months with known outcomes, {v2.green_months} are green, "
        f"{v2.orange_months} orange and {v2.red_months} red.",
        f"(ROC-AUC {red.roc_auc.iloc[0]:.3f} and {red.roc_auc.iloc[1]:.3f})",
        f"The last {(status['performance_status'] == 'pending').sum()} months still wait",
        f"road surface (highest PSI {psi['surf']:.2f}) and weather conditions ({psi['atm']:.2f})",
        f"{v1.red_months} of the {v1.months_with_outcomes} months were red",
        f"a field with {inc.missing_vma['vma_missing']:.0%} of missing values",
        f"from {inc.road_user_motorcycle_share['none (healthy month)']:.0%} to "
        f"{inc.road_user_motorcycle_share['more_motorbikes']:.0%} of people is **not** detected "
        f"(PSI {inc.psi_road_user['more_motorbikes']:.2f})",
        f"{sql['metric'].nunique()} indicators recomputed in BigQuery over {sql['month'].nunique()} months",
        f"{int(checks['people']):,} people",
        f"Outcomes arrive {config.OUTCOME_DELAY_DAYS} days later",
        f"The {config.OUTCOME_DELAY_DAYS}-day delay",
        f"watch at {config.PSI_WATCH:.2f}, strong at {config.PSI_STRONG:.2f}",
        f"beyond {config.SD_ORANGE:.0f} standard deviations of {config.REFERENCE_YEAR}, red beyond {config.SD_RED:.0f}",
        "never passed 0.01",      # checked above
        "only 12 months of 2023",
    ]


def test_readme_numbers_match_the_results():
    text = " ".join(README.split())
    missing = [s for s in expected_sentences() if s not in text]
    assert not missing, missing


def test_readme_has_no_unchecked_number():
    """Remove the checked sentences: only years, list numbers and versions may remain."""
    text = " ".join(re.sub(r"```.*?```", "", README, flags=re.S).split())
    for sentence in expected_sentences():
        text = text.replace(sentence, "")
    text = re.sub(r"Python 3\.12|Licence Ouverte 2\.0|\b[1-5]\. \*\*", "", text)
    left = [n for n in re.findall(r"\d[\d.,]*\d|\d", text) if n not in {str(y) for y in config.YEARS}]
    assert not left, left
