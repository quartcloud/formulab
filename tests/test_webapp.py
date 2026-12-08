"""Phase 5 (M4) web UI — contract tests driven via Streamlit AppTest.

The app (src/formulab/webapp.py) is a pure UI layer over the existing engine
seams: formulab.cli's optimize path and formulab.store. These tests pin the
widget contract (stable keys) and the first-iteration behaviors: boot with no
studies, create a study, request a candidate batch, ingest results, view
convergence, archived = read-only.

Store-level archive enforcement is already covered by tests/test_store.py;
here we assert the UI surfaces it (warning banner, disabled controls).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from formulab import store
from formulab.dataset import Run
from formulab.spec import spec_from_dict

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "formulab" / "webapp.py"

SPEC = {
    "name": "demo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 5.0},
    ],
    "responses": [{"name": "y", "direction": "maximize"}],
}

RUNS_CSV = (
    "run_id,x1,x2,y\n"
    "r1,1.0,1.0,2.0\n"
    "r2,2.0,2.0,3.5\n"
    "r3,3.0,1.5,3.0\n"
    "r4,4.0,4.0,5.0\n"
    "r5,5.0,2.5,4.5\n"
    "r6,6.0,3.5,6.0\n"
)

PAGES = ["Overview", "New study", "Data", "Request candidates", "Ingest results"]


@pytest.fixture()
def home(tmp_path, monkeypatch):
    """Isolated FORMULAB_HOME; store.py reads the env var at call time."""
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def boot() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=300)
    at.run(timeout=300)
    return at


def no_exception(at: AppTest) -> None:
    assert not at.exception, [str(e.value) for e in at.exception]


def goto(at: AppTest, page: str) -> AppTest:
    at.get_by_key("nav-page").set_value(page)
    at.run(timeout=300)
    return at


def select_study(at: AppTest, name: str) -> AppTest:
    at.get_by_key("study-select").set_value(name)
    at.run(timeout=300)
    return at


def make_study(name: str = "demo") -> None:
    store.create_study(name, spec_from_dict(SPEC))


def seed_runs(name: str = "demo") -> None:
    store.append_runs(
        name,
        [
            Run(run_id="r1", values={"x1": 1.0, "x2": 1.0}, responses={"y": 2.0}),
            Run(run_id="r2", values={"x1": 2.0, "x2": 2.0}, responses={"y": 3.5}),
            Run(run_id="r3", values={"x1": 3.0, "x2": 1.5}, responses={"y": 3.0}),
            Run(run_id="r4", values={"x1": 4.0, "x2": 4.0}, responses={"y": 5.0}),
            Run(run_id="r5", values={"x1": 5.0, "x2": 2.5}, responses={"y": 4.5}),
            Run(run_id="r6", values={"x1": 6.0, "x2": 3.5}, responses={"y": 6.0}),
        ],
    )


def all_text(at: AppTest) -> str:
    parts = []
    for coll in (at.markdown, at.caption, at.info, at.warning, at.success, at.error):
        parts.extend(str(e.value) for e in coll)
    return " ".join(parts)


# --------------------------------------------------------------------------
# boot / onboarding
# --------------------------------------------------------------------------


def test_boots_with_no_studies_shows_onboarding(home):
    at = boot()
    no_exception(at)
    assert "No studies" in all_text(at)


# --------------------------------------------------------------------------
# study creation wizard
# --------------------------------------------------------------------------


def test_create_study_from_pasted_spec(home):
    at = boot()
    goto(at, "New study")
    at.get_by_key("new-study-name").set_value("demo")
    at.get_by_key("new-study-spec").set_value(json.dumps(SPEC))
    at.get_by_key("create-study").click()
    at.run(timeout=300)
    no_exception(at)
    assert [s.name for s in store.list_studies()] == ["demo"]
    assert any("demo" in str(e.value) for e in at.success)


def test_create_study_with_invalid_spec_shows_error(home):
    at = boot()
    goto(at, "New study")
    at.get_by_key("new-study-name").set_value("demo")
    at.get_by_key("new-study-spec").set_value("{not valid json")
    at.get_by_key("create-study").click()
    at.run(timeout=300)
    no_exception(at)  # the app surfaces the error, it does not crash
    assert len(at.error) >= 1
    assert store.list_studies() == []


# --------------------------------------------------------------------------
# request candidates (the engine seam)
# --------------------------------------------------------------------------


def test_request_candidates_end_to_end(home):
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    at.get_by_key("req-n").set_value(2)
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    # a candidates table with the requested number of rows is rendered
    tables = [e.value for e in at.dataframe]
    assert any(isinstance(t, pd.DataFrame) and len(t) == 2 for t in tables)
    # the iteration is audited in the store and pending runs appended
    assert len(store.iterations("demo")) == 1
    summary = {s.name: s for s in store.list_studies()}["demo"]
    assert summary.n_pending == 2


# --------------------------------------------------------------------------
# results ingest
# --------------------------------------------------------------------------


def test_ingest_results_from_pasted_csv(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Ingest results")
    at.get_by_key("ingest-csv").set_value(RUNS_CSV)
    at.get_by_key("ingest-submit").click()
    at.run(timeout=300)
    no_exception(at)
    eff = store.effective_runs("demo")
    assert {r.run_id for r in eff} == {"r1", "r2", "r3", "r4", "r5", "r6"}
    assert any("6" in str(e.value) for e in at.success)


# --------------------------------------------------------------------------
# archived studies are read-only in the UI
# --------------------------------------------------------------------------


def test_archived_study_shows_readonly_warning(home):
    make_study()
    seed_runs()
    store.archive_study("demo")
    at = boot()
    select_study(at, "demo")
    no_exception(at)
    assert "archived" in all_text(at).lower()
    goto(at, "Request candidates")
    no_exception(at)
    assert "archived" in all_text(at).lower()
    # no writes happened
    assert store.iterations("demo") == []


# --------------------------------------------------------------------------
# overview / convergence dashboard
# --------------------------------------------------------------------------


def test_overview_shows_convergence_after_iteration(home):
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    goto(at, "Overview")
    no_exception(at)
    text = all_text(at).lower()
    assert "stable" in text  # convergence report rendered
    assert "completed" in text  # run-state summary rendered


# --------------------------------------------------------------------------
# data page
# --------------------------------------------------------------------------


def test_data_page_lists_effective_runs(home):
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Data")
    no_exception(at)
    tables = [e.value for e in at.dataframe]
    assert any(
        isinstance(t, pd.DataFrame)
        and set(t.get("run_id", pd.Series(dtype=object))) >= {"r1", "r6"}
        for t in tables
    )


def test_overview_renders_categorical_predictor(home):
    """spec.predictors is a union (PredictorSpec | CategoricalSpec); the
    Overview predictor table must render both kinds without crashing."""
    cat_spec = {
        "name": "catdemo",
        "predictors": [
            {"name": "x1", "min": 0.0, "max": 10.0},
            {"name": "material", "levels": ["A", "B"], "ordered": False},
        ],
        "responses": [{"name": "y", "direction": "maximize"}],
    }
    store.create_study("catdemo", spec_from_dict(cat_spec))
    at = boot()
    select_study(at, "catdemo")
    goto(at, "Overview")
    no_exception(at)
    tables = [e.value for e in at.dataframe]
    pred_table = next(
        (t for t in tables if isinstance(t, pd.DataFrame) and "name" in t.columns), None
    )
    assert pred_table is not None
    assert set(pred_table["name"]) >= {"x1", "material"}
