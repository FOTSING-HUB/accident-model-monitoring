"""The app runs every page without error, on the committed results/ files only."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1].as_posix()
PAGES = ["page_overview", "page_performance", "page_drift", "page_alerts", "page_incidents"]


def run_page(name: str) -> AppTest:
    script = f"""
import sys; sys.path.insert(0, r"{ROOT}")
import app.streamlit_app as a
a.sidebar()
a.{name}()
"""
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("name", PAGES)
def test_page_runs(name):
    assert not run_page(name).exception


def test_overview_explains_a_pending_month_in_plain_words():
    at = run_page("page_overview")
    at.selectbox[0].set_value("2025-12").run()
    text = " ".join(m.value for m in at.markdown)
    assert "not known yet" in text and "Pending" in text


def test_every_indicator_and_segment_can_be_shown():
    at = run_page("page_performance")
    for metric in at.selectbox[0].options:
        at.selectbox[0].set_value(metric).run()
        assert not at.exception
    for segment in at.selectbox[1].options:
        at.selectbox[1].set_value(segment).run()
        assert not at.exception


def test_texts_follow_the_result_files(tmp_path):
    """Change the numbers in a COPY of results/: the sentences must change too."""
    import shutil
    import pandas as pd
    copy = tmp_path / "results"
    shutil.copytree(Path(ROOT) / "results", copy)
    rules = pd.read_csv(copy / "rules_comparison.csv")
    rules.loc[rules["rules_version"] == "v1", "red_months"] = 19
    rules.to_csv(copy / "rules_comparison.csv", index=False)
    inc = pd.read_csv(copy / "incidents/incident_summary.csv")
    inc.loc[inc["incident"] == "vma_missing", "missing_vma"] = 0.777
    inc.to_csv(copy / "incidents/incident_summary.csv", index=False)

    def text(page):
        at = AppTest.from_string(f"""
import sys; sys.path.insert(0, r"{ROOT}")
from pathlib import Path
import app.streamlit_app as a
original = a.RESULTS
a.RESULTS = Path(r"{copy.as_posix()}")
try:
    a.{page}()
finally:
    a.RESULTS = original
""", default_timeout=60).run()
        assert not at.exception
        return " ".join(m.value for m in at.markdown)

    assert "19 of" in text("page_alerts")
    page = text("page_incidents")
    assert "77.7%" in page and "below the 0.1 watch level, so **not detected**" in page

    # Same files changed again, no restart: new values AND new conclusions.
    inc.loc[inc["incident"] == "more_motorbikes", ["psi_road_user", "pr_auc_change"]] = [0.31, -0.02]
    inc.loc[inc["incident"] == "format_change", "quality_status"] = "green"
    inc.to_csv(copy / "incidents/incident_summary.csv", index=False)
    page = text("page_incidents")
    assert "above the 0.1 watch level, so **detected**" in page and "went down (-0.0200)" in page
    assert "did **not detect** it" in page and "A better PR-AUC" not in page
