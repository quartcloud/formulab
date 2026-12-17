"""Phase 5 (M4) web UI — contract tests driven via Streamlit AppTest.

The app (src/formulab/webapp.py) is a pure UI layer over the existing engine
seams: formulab.cli's optimize path and formulab.store. These tests pin the
widget contract (stable keys) and the behaviors: boot with no studies, create
a study, request a candidate batch, ingest results, view convergence, archived
= read-only, seed-data upload, the Workflow splash landing page, and help
tooltips on every input widget.

Store-level archive enforcement is already covered by tests/test_store.py;
here we assert the UI surfaces it (warning banner, disabled controls).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from formulab import store, webapp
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

PAGES = ["Workflow", "Overview", "New study", "Seed data", "Data", "Iterations", "Analyze", "Request candidates", "Ingest results"]

SPARSE_SPEC = {
    "name": "sparse_demo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 5.0},
    ],
    "responses": [{"name": "y", "direction": "maximize"}],
    "sparsity_budget": 1,
}

GROUPS_JSON = '[{"name": "both", "members": ["x1", "x2"], "max_active": 1}]'


def _active_counts(df: pd.DataFrame) -> pd.Series:
    """Active predictors per row (off-value = min = 0.0 for x1/x2)."""
    return (df["x1"] != 0.0).astype(int) + (df["x2"] != 0.0).astype(int)

SEED_NO_RUNID_CSV = "x1,x2,y\n1.0,1.0,2.0\n2.0,2.0,3.5\n3.0,1.5,3.0\n"

# input widgets that must carry a help tooltip (syntax/format guidance)
HELPED_WIDGETS = {
    "New study": ["new-study-name", "new-study-spec-file", "new-study-spec",
                  "new-study-sparsity-on", "new-study-sparsity-budget", "new-study-card-groups"],
    "Seed data": ["seed-file", "seed-csv"],
    "Request candidates": [
        "req-n", "req-seed", "req-n-explore", "req-model",
        "req-target", "req-weights", "req-constraints", "req-rounding",
        "req-no-warm-start", "req-sparsity-override", "req-sparsity-budget",
        "req-sparsity-explore",
    ],
    "Analyze": ["corr-cluster", "corr-interaction-response",
                "resp-profile-candidate", "resp-profile-show-inputs",
                "resp-profile-gen-filter", "resp-profile-kind-filter",
                "sens-response", "sens-x", "sens-y"],
    "Ingest results": ["ingest-file", "ingest-csv"],
}


def widget_help(at: AppTest) -> dict:
    """key -> help tooltip text for every input widget on the current page."""
    out = {}
    for coll in (
        at.text_input, at.text_area, at.number_input, at.selectbox,
        at.file_uploader, at.checkbox, at.multiselect,
    ):
        for w in coll:
            out[w.key] = getattr(w.proto, "help", "")
    return out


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
    # P1 nav shell: navigation state lives in session_state["nav-page"],
    # driven by grouped edgeless buttons (no radio widget to set_value).
    at.session_state["nav-page"] = page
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


def _seed_sparse_runs(name: str = "sparse_demo", n: int = 6) -> None:
    """Observed runs that respect the study's sparsity budget (<= 1 active):
    x1 varies, x2 parked at its off-value (0.0).  Since 2026-12-09 the
    budget constrains proposals only — dense rows would also be accepted —
    but the fixture seeds conforming runs for realism."""
    store.append_runs(
        name,
        [
            Run(run_id=f"r{i}", values={"x1": 1.0 + i, "x2": 0.0}, responses={"y": 1.0 + i})
            for i in range(n)
        ],
    )


def _batch_df(at: AppTest) -> pd.DataFrame:
    """The rendered candidate batch table (has a 'kind' column)."""
    tables = [e.value for e in at.dataframe]
    return next(
        t for t in tables
        if isinstance(t, pd.DataFrame) and "kind" in getattr(t, "columns", [])
    )


def all_text(at: AppTest) -> str:
    parts = []
    for coll in (
        at.markdown, at.caption, at.info, at.warning, at.success, at.error,
        at.header, at.subheader,
    ):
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
    # archived studies leave the dropdown by default (Chris, 2026-12-15)
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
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


def test_correlations_page_renders_from_runs(home):
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    text = all_text(at).lower()
    assert "Correlations" in [t.label for t in at.tabs]  # P2: tab label is the title
    assert "pearson" in text  # legend caption explains the encoding


def test_correlations_page_shows_onboarding_when_no_studies(home):
    at = boot()
    goto(at, "Analyze")
    no_exception(at)
    assert "no studies yet" in all_text(at).lower()


def test_correlations_page_is_readonly_for_archived_study(home):
    make_study()
    seed_runs()
    store.archive_study("demo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "archived" in all_text(at).lower()


# --------------------------------------------------------------------------
# correlations v2 (Chris, 2026-12-16): significance cells, response↔response
# and predictor↔response tables, influence facets, interaction leaderboard
# --------------------------------------------------------------------------

CORR_WEB_SPEC = {
    "name": "corr_web",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 5.0},
    ],
    "responses": [
        {"name": "y1", "direction": "maximize"},
        {"name": "y2", "direction": "minimize"},
    ],
}


def _boot_corr_web(home) -> AppTest:
    store.create_study("corr_web", spec_from_dict(CORR_WEB_SPEC))
    store.append_runs(
        "corr_web",
        [
            Run(run_id=f"r{i}", values={"x1": float(i), "x2": float(i % 3)},
                responses={"y1": float(i), "y2": float(-i)})
            for i in range(1, 7)
        ],
    )
    at = boot()
    select_study(at, "corr_web")
    goto(at, "Analyze")
    no_exception(at)
    return at


def _dfs(at: AppTest) -> list[pd.DataFrame]:
    return [e.value for e in at.dataframe if isinstance(e.value, pd.DataFrame)]


def _profile_summary(at: AppTest) -> pd.DataFrame:
    """Content-based lookup for the Response profiles summary table.

    After the P2 tab consolidation every tab's dataframes are in the AppTest
    tree at once, so index access (at.dataframe[0]) is ambiguous.
    """
    matches = [e.value for e in at.dataframe
               if isinstance(e.value, pd.DataFrame)
               and {"generation", "run_id"} <= set(e.value.columns)]
    assert len(matches) == 1, f"expected exactly 1 profile summary table, got {len(matches)}"
    return matches[0]


def test_correlations_v2_covariance_table_has_significance_cells(home):
    at = _boot_corr_web(home)
    cov = next(
        t for t in _dfs(at)
        if list(t.index) == ["x1", "x2"] and list(t.columns) == ["x1", "x2"]
    )
    # self-correlation r = 1 -> p = 0 -> "***"; cells are signed display strings
    assert cov.loc["x1", "x1"] == "+1.00***"
    assert cov.loc["x2", "x2"] == "+1.00***"
    # off-diagonal is symmetric
    assert cov.loc["x1", "x2"] == cov.loc["x2", "x1"]


def test_correlations_v2_response_response_table(home):
    at = _boot_corr_web(home)
    rr = next(
        t for t in _dfs(at)
        if list(t.index) == ["y1 ↑", "y2 ↓"] and list(t.columns) == ["y1 ↑", "y2 ↓"]
    )
    assert rr.loc["y1 ↑", "y1 ↑"] == "+1.00***"
    # y2 = -y1 exactly -> r = -1 -> "-1.00***"
    assert rr.loc["y1 ↑", "y2 ↓"] == "-1.00***"
    assert rr.loc["y2 ↓", "y1 ↑"] == "-1.00***"


def test_correlations_v2_predictor_response_table(home):
    at = _boot_corr_web(home)
    pr = next(
        t for t in _dfs(at)
        if list(t.index) == ["x1", "x2"] and list(t.columns) == ["y1 ↑", "y2 ↓"]
    )
    # y1 tracks x1 exactly -> Spearman rho = +1; y2 = -y1 -> -1
    assert pr.loc["x1", "y1 ↑"] == "+1.00***"
    assert pr.loc["x1", "y2 ↓"] == "-1.00***"
    # x2 is only weakly structured -> signed display string, no crash
    assert pr.loc["x2", "y1 ↑"][0] in "+-"


def test_correlations_v2_interaction_leaderboard(home):
    at = _boot_corr_web(home)
    sel = at.get_by_key("corr-interaction-response")
    assert sel.options == ["y1", "y2"]
    lb = next(t for t in _dfs(at) if list(t.columns) == ["pair", "ΔR²", "coherence"])
    # 2 correlatable predictors -> exactly one unordered pair
    assert len(lb) == 1
    assert lb.iloc[0]["pair"] == "x1 × x2"
    assert float(lb.iloc[0]["ΔR²"]) >= 0.0
    # fixture responses are perfectly linear in x1 (no interaction signal
    # anywhere) -> empty coherence map -> neutral 0.0; the value semantics
    # (fraction of responses, degenerate exclusion) are pinned by the
    # interaction_coherence tests in test_viz.py
    assert 0.0 <= float(lb.iloc[0]["coherence"]) <= 1.0


def test_correlations_v2_cluster_checkbox_preserves_values(home):
    at = _boot_corr_web(home)
    before = next(
        t for t in _dfs(at)
        if list(t.columns) == ["x1", "x2"] and list(t.index) == ["x1", "x2"]
    )
    at.get_by_key("corr-cluster").check()
    at.run(timeout=300)
    no_exception(at)
    after = next(
        t for t in _dfs(at)
        if set(t.columns) == {"x1", "x2"} and set(t.index) == {"x1", "x2"}
    )
    # clustering reorders but never changes the value multiset
    assert sorted(before.values.flatten().tolist()) == sorted(after.values.flatten().tolist())


def test_cluster_styler_keeps_sign_colors_and_colors_diagonal_by_cluster():
    # Chris, 2026-12-16: the gray wash buried the sign coloring (most cells
    # of a wide table are cross-cluster). With clustering ON every cell must
    # keep its sign color, and cluster identity is marked on the diagonal:
    # same-cluster predictors share a diagonal color, different clusters
    # differ. (streamlit's dataframe canvas renders cell backgrounds but
    # ignores header/border CSS, so the diagonal is the identity axis.)
    from formulab.webapp import _cluster_styler
    table = pd.DataFrame(
        [["+1.00***", "+0.80***", "-0.60***"],
         ["+0.80***", "+1.00***", "-0.90***"],
         ["-0.60***", "-0.90***", "+1.00***"]],
        index=["x1", "x2", "x3"], columns=["x1", "x2", "x3"],
    )
    labels = {"x1": 1, "x2": 2, "x3": 2}
    html = _cluster_styler(table, labels).to_html()
    # no gray wash anywhere
    assert "rgba(128, 128, 128" not in html
    # sign colors survive off-diagonal: x1-x2 positive -> blue, x1-x3 negative -> red
    assert "rgba(76, 120, 168" in html
    assert "rgba(200, 36, 35" in html
    # diagonal cells carry cluster colors
    rules = re.findall(r"([#A-Za-z0-9_,\s]+)\{\s*(background-color:[^;}]+)", html)

    def bg_of_cell(row: int, col: int):
        for sel, bg in rules:
            if f"_row{row}_col{col}" in sel:
                return bg.strip()
        return None

    d_x1 = bg_of_cell(0, 0)  # cluster 1
    d_x2 = bg_of_cell(1, 1)  # cluster 2
    d_x3 = bg_of_cell(2, 2)  # cluster 2
    assert d_x1 is not None and d_x2 is not None
    assert d_x2 == d_x3  # same cluster -> same diagonal color
    assert d_x1 != d_x2  # different clusters -> different colors


def test_leaderboard_styler_bands_coherence_column():
    # Chris, 2026-12-16: coherence cells carry the green/yellow/red
    # noise-band backgrounds (k = coherence x informative responses)
    from formulab.webapp import _leaderboard_styler
    lb = pd.DataFrame(
        [
            {"pair": "x1 × x2", "ΔR²": 0.30, "coherence": 5 / 17},
            {"pair": "x1 × x3", "ΔR²": 0.10, "coherence": 4 / 17},
            {"pair": "x2 × x3", "ΔR²": 0.05, "coherence": 3 / 17},
        ]
    )
    html = _leaderboard_styler(lb, 17).to_html()
    assert "rgba(46, 160, 67" in html        # green: k >= 5
    assert "rgba(212, 160, 23" in html       # yellow: k == 4
    assert "rgba(200, 36, 35, 0.18)" in html  # red: k <= 3


def test_interaction_caption_explains_noise_bands(home):
    # Chris, 2026-12-16: the caption must state the threshold metrics
    at = _boot_corr_web(home)
    text = all_text(at).lower()
    assert "mechanism candidate" in text
    assert "noise ceiling" in text
    assert "chance-level" in text


def test_correlations_v2_section_headers(home):
    at = _boot_corr_web(home)
    text = all_text(at).lower()
    assert "covariance" in text
    assert "response ↔ response" in text
    assert "predictor ↔ response" in text
    assert "influence on responses" in text
    assert "interaction pairs" in text
    assert "pearson" in text  # legend caption retained


def test_correlations_v2_single_predictor_study_degrades_gracefully(home):
    spec = {
        "name": "solo",
        "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
        "responses": [{"name": "y", "direction": "maximize"}],
    }
    store.create_study("solo", spec_from_dict(spec))
    store.append_runs(
        "solo",
        [Run(run_id=f"r{i}", values={"x1": float(i)}, responses={"y": float(i)})
         for i in range(1, 7)],
    )
    at = boot()
    select_study(at, "solo")
    goto(at, "Analyze")
    no_exception(at)
    # no pairs exist -> no leaderboard table, but the page still renders
    assert not any("pair" in t.columns for t in _dfs(at))
    assert "covariance" in all_text(at).lower()


# --------------------------------------------------------------------------
# response-profiles page (M5): latest-batch candidate view
# --------------------------------------------------------------------------


def _batch_record(*cands, iteration=1):
    """An iteration audit record shaped like the CLI writes."""
    return {
        "iteration": iteration,
        "candidates": [
            {"run_id": rid, "kind": kind, "score": score, "values": {},
             "predicted": {r: [m, s] for r, (m, s) in pred.items()}}
            for rid, kind, score, pred in cands
        ],
    }


def test_response_profiles_page_renders_latest_batch(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
        ("c2", "exploratory", 0.4, {"y": (30.0, 3.0)}),
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "Response profiles" in [t.label for t in at.tabs]  # P2: tab label is the title
    assert "resp-profile-candidate" in widget_help(at)
    # summary table + faceted chart replace the old tables+strip (Chris, 2026-12-11);
    # input (predictor) columns shown by default since 2026-12-15 (Chris)
    summary_df = _profile_summary(at)
    assert list(summary_df.columns) == ["generation", "run_id", "kind", "score", "x1", "x2", "y ↑"]
    assert summary_df["generation"].tolist() == [1, 1]
    assert summary_df["run_id"].tolist() == ["c1", "c2"]
    assert summary_df["y ↑"].tolist() == [50.0, 30.0]


def test_response_profiles_selecting_candidate_reruns_cleanly(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
        ("c2", "exploratory", 0.4, {"y": (30.0, 3.0)}),
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    at.get_by_key("resp-profile-candidate").set_value("c2")
    at.run(timeout=300)
    no_exception(at)
    # the faceted chart is not an AppTest-visible element (probed); the summary
    # table stays intact across candidate switches
    summary_df = _profile_summary(at)
    assert summary_df["y ↑"].tolist() == [50.0, 30.0]


def test_response_profiles_page_onboarding_when_no_studies(home):
    at = boot()
    goto(at, "Analyze")
    no_exception(at)
    assert "no studies yet" in all_text(at).lower()


def test_response_profiles_page_empty_without_iterations(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "no candidates yet" in all_text(at).lower()


def test_response_profiles_generation_filter_narrows_table(home):
    # Chris, 2026-12-16: view ALL generations, filter to specific ones
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
        ("c2", "exploratory", 0.4, {"y": (30.0, 3.0)}),
    ))
    store.append_iteration("demo", _batch_record(
        ("c3", "optimal", 0.8, {"y": (40.0, 1.0)}),
        iteration=2,
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    # default: every generation visible, oldest first
    summary_df = _profile_summary(at)
    assert summary_df["generation"].tolist() == [1, 1, 2]
    assert summary_df["run_id"].tolist() == ["c1", "c2", "c3"]
    # narrow to generation 2 only
    at.get_by_key("resp-profile-gen-filter").set_value([2])
    at.run(timeout=300)
    no_exception(at)
    summary_df = _profile_summary(at)
    assert summary_df["generation"].tolist() == [2]
    assert summary_df["run_id"].tolist() == ["c3"]


def test_response_profiles_kind_filter_narrows_table(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
        ("c2", "exploratory", 0.4, {"y": (30.0, 3.0)}),
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    at.get_by_key("resp-profile-kind-filter").set_value(["optimal"])
    at.run(timeout=300)
    no_exception(at)
    summary_df = _profile_summary(at)
    assert summary_df["run_id"].tolist() == ["c1"]
    assert summary_df["kind"].tolist() == ["optimal"]


def test_response_profiles_filters_empty_result_shows_caption(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    at.get_by_key("resp-profile-gen-filter").set_value([])
    at.run(timeout=300)
    no_exception(at)
    assert "no candidates match" in all_text(at).lower()


def test_response_profiles_page_is_readonly_for_archived_study(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _batch_record(("c1", "optimal", 0.9, {"y": (1.0, 0.0)})))
    store.archive_study("demo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "archived" in all_text(at).lower()


# --------------------------------------------------------------------------
# Pareto front page (M5): response-space dominance view (mockup 4, option a)
# --------------------------------------------------------------------------

PARETO_SPEC = {
    "name": "paredemo",
    "predictors": [{"name": "x1", "min": 0.0, "max": 10.0}],
    "responses": [
        {"name": "yield", "direction": "maximize"},
        {"name": "cost", "direction": "minimize"},
    ],
}


def test_pareto_front_page_renders_for_two_objectives(home):
    store.create_study("paredemo", spec_from_dict(PARETO_SPEC))
    store.append_runs(
        "paredemo",
        [
            Run(run_id=f"r{i}", values={"x1": float(i)},
                responses={"yield": float(i), "cost": 10.0 - float(i)})
            for i in range(6)
        ],
    )
    at = boot()
    select_study(at, "paredemo")
    goto(at, "Analyze")
    no_exception(at)
    assert "Pareto front" in [t.label for t in at.tabs]  # P2: tab label is the title


def test_pareto_front_page_onboarding_when_no_studies(home):
    at = boot()
    goto(at, "Analyze")
    no_exception(at)
    assert "no studies yet" in all_text(at).lower()


def test_pareto_front_page_needs_two_objectives(home):
    make_study()  # single-response spec → no Pareto view
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "needs 2+" in all_text(at).lower()


def test_pareto_front_page_empty_without_data(home):
    store.create_study("paredemo", spec_from_dict(PARETO_SPEC))
    at = boot()
    select_study(at, "paredemo")
    goto(at, "Analyze")
    no_exception(at)
    assert "no data yet" in all_text(at).lower()


def test_pareto_front_page_is_readonly_for_archived_study(home):
    store.create_study("paredemo", spec_from_dict(PARETO_SPEC))
    store.archive_study("paredemo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    select_study(at, "paredemo")
    goto(at, "Analyze")
    no_exception(at)
    assert "archived" in all_text(at).lower()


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


# --------------------------------------------------------------------------
# workflow splash page (the app's front door)
# --------------------------------------------------------------------------


def test_workflow_splash_is_the_landing_page(home):
    at = boot()
    no_exception(at)
    # boot lands on Workflow, not Overview
    assert at.session_state["nav-page"] == "Workflow"
    text = all_text(at)
    for step in ("New study", "Seed data", "Request candidates", "Ingest results"):
        assert step in text


def test_workflow_page_is_reachable_from_nav(home):
    make_study()
    at = boot()
    goto(at, "Workflow")
    no_exception(at)
    assert "Workflow" in all_text(at)


# --------------------------------------------------------------------------
# seed data page
# --------------------------------------------------------------------------


def test_seed_page_pastes_csv_end_to_end(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Seed data")
    at.get_by_key("seed-csv").set_value(SEED_NO_RUNID_CSV)
    at.get_by_key("seed-submit").click()
    at.run(timeout=300)
    no_exception(at)
    eff = store.effective_runs("demo")
    assert {r.run_id for r in eff} == {"s00000", "s00001", "s00002"}
    assert any("3" in str(e.value) for e in at.success)


def test_seed_page_uploads_csv_file(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Seed data")
    at.get_by_key("seed-file").set_value(
        [("seed.csv", SEED_NO_RUNID_CSV.encode(), "text/csv")]
    )
    at.get_by_key("seed-submit").click()
    at.run(timeout=300)
    no_exception(at)
    eff = store.effective_runs("demo")
    assert len(eff) == 3


def test_seed_page_rejects_invalid_rows_without_writing(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Seed data")
    # x1 = 99.0 is out of bounds [0, 10]
    at.get_by_key("seed-csv").set_value("x1,x2,y\n99.0,1.0,2.0\n")
    at.get_by_key("seed-submit").click()
    at.run(timeout=300)
    no_exception(at)  # the app surfaces the error, it does not crash
    assert len(at.error) >= 1
    assert len(store.effective_runs("demo")) == 0


def test_seed_page_is_readonly_for_archived_study(home):
    make_study()
    store.archive_study("demo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    select_study(at, "demo")
    goto(at, "Seed data")
    no_exception(at)
    assert "archived" in all_text(at).lower()
    assert len(store.effective_runs("demo")) == 0


def test_seed_page_shows_onboarding_when_no_studies(home):
    at = boot()
    goto(at, "Seed data")
    no_exception(at)
    assert "No studies" in all_text(at)


# --------------------------------------------------------------------------
# help tooltips (syntax/format guidance on every input widget)
# --------------------------------------------------------------------------


def test_every_input_widget_has_a_help_tooltip(home):
    make_study()
    # The Response profiles tab only renders its candidate selectbox once a
    # batch exists; seed one so the contract covers it (the empty state is
    # pinned by test_response_profiles_page_empty_without_iterations).
    store.append_iteration("demo", _batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
    ))
    # The Sensitivity page only renders its selectboxes once a run exists;
    # seed some so the contract covers it (empty state pinned by its own test).
    store.append_runs("demo", [
        Run(run_id=f"s{i}", values={"x1": float(i), "x2": float(i % 3)},
            responses={"y": float(i)})
        for i in range(6)
    ])
    at = boot()
    for page, keys in HELPED_WIDGETS.items():
        goto(at, page)
        no_exception(at)
        help_map = widget_help(at)
        for key in keys:
            assert key in help_map, f"{key} missing on page {page!r}"
            assert help_map[key].strip(), f"{key} on {page!r} has no help text"


# --------------------------------------------------------------------------
# sparsity & cardinality UI (phase 2)
# --------------------------------------------------------------------------


def test_new_study_page_sparsity_controls_inject_into_spec(home):
    at = boot()
    goto(at, "New study")
    at.get_by_key("new-study-name").set_value("demo")
    at.get_by_key("new-study-spec").set_value(json.dumps(SPEC))
    at.get_by_key("new-study-sparsity-on").set_value(True)
    at.run(timeout=300)  # checkbox checked -> budget input enables
    at.get_by_key("new-study-sparsity-budget").set_value(1)
    at.get_by_key("new-study-card-groups").set_value(GROUPS_JSON)
    at.get_by_key("create-study").click()
    at.run(timeout=300)
    no_exception(at)
    assert [s.name for s in store.list_studies()] == ["demo"]
    spec = store.load_spec("demo")
    assert spec.sparsity_budget == 1
    assert len(spec.cardinality_groups) == 1
    assert spec.cardinality_groups[0].name == "both"
    assert spec.cardinality_groups[0].max_active == 1


def test_request_page_sparsity_override_flows_to_candidates(home):
    # Spec has NO budget, but observed rows are sparse (1 active predictor), so
    # they satisfy the budget=1 override the gate enforces during generation.
    make_study()
    _seed_sparse_runs("demo")
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    at.get_by_key("req-sparsity-override").set_value(True)
    at.run(timeout=300)  # checkbox checked -> override input enables
    at.get_by_key("req-sparsity-budget").set_value(1)
    at.get_by_key("req-n").set_value(2)
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    df = _batch_df(at)
    assert len(df) == 2
    assert _active_counts(df).max() <= 1


def test_request_page_dense_explore_selectbox(home):
    store.create_study("sparse_demo", spec_from_dict(SPARSE_SPEC))
    _seed_sparse_runs("sparse_demo")
    at = boot()
    select_study(at, "sparse_demo")
    goto(at, "Request candidates")
    at.get_by_key("req-n-explore").set_value(2)
    at.get_by_key("req-sparsity-explore").set_value("Dense explore")
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    df = _batch_df(at)
    explore = df[df["kind"] == "explore"]
    assert len(explore) == 2
    # dense explore opts out of the budget: both predictors can be active
    assert _active_counts(explore).max() == 2
    # the budget still binds the optimal picks
    optimal = df[df["kind"] == "optimal"]
    assert _active_counts(optimal).max() <= 1


def test_overview_shows_sparsity_posture(home):
    store.create_study("sparse_demo", spec_from_dict(SPARSE_SPEC))
    at = boot()
    select_study(at, "sparse_demo")
    goto(at, "Overview")
    no_exception(at)
    text = all_text(at).lower()
    assert "budget" in text
    assert "exploratory" in text


# --------------------------------------------------------------------------
# formula responses UI (item 2)
# --------------------------------------------------------------------------


FORMULA_SPEC = {
    "name": "formulademo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 5.0},
    ],
    "responses": [
        {"name": "cost", "direction": "minimize", "formula": "2*x1 + 3*x2"},
        {"name": "y", "direction": "maximize"},
    ],
}


def _responses_table(at: AppTest) -> pd.DataFrame:
    """The Overview responses table (identified by its 'direction' column)."""
    tables = [e.value for e in at.dataframe]
    return next(
        t for t in tables
        if isinstance(t, pd.DataFrame) and "direction" in getattr(t, "columns", [])
    )


def test_new_study_spec_help_documents_formula_key(home):
    at = boot()
    goto(at, "New study")
    no_exception(at)
    assert "formula" in widget_help(at)["new-study-spec"]


def test_create_study_with_formula_response_via_ui(home):
    at = boot()
    goto(at, "New study")
    at.get_by_key("new-study-name").set_value("formulademo")
    at.get_by_key("new-study-spec").set_value(json.dumps(FORMULA_SPEC))
    at.get_by_key("create-study").click()
    at.run(timeout=300)
    no_exception(at)
    spec = store.load_spec("formulademo")
    assert spec.response("cost").formula == "2*x1 + 3*x2"
    assert spec.response("y").formula is None


def test_create_study_rejects_invalid_formula_via_ui(home):
    bad = json.loads(json.dumps(FORMULA_SPEC))
    bad["responses"][0]["formula"] = "2*x1 +"  # syntax error
    at = boot()
    goto(at, "New study")
    at.get_by_key("new-study-name").set_value("formulademo")
    at.get_by_key("new-study-spec").set_value(json.dumps(bad))
    at.get_by_key("create-study").click()
    at.run(timeout=300)
    no_exception(at)  # the app surfaces the error, it does not crash
    assert len(at.error) >= 1
    assert store.list_studies() == []


def test_overview_shows_formula_responses(home):
    store.create_study("formulademo", spec_from_dict(FORMULA_SPEC))
    at = boot()
    select_study(at, "formulademo")
    goto(at, "Overview")
    no_exception(at)
    table = _responses_table(at)
    by_name = table.set_index("name")
    assert by_name.loc["cost", "formula"] == "2*x1 + 3*x2"
    assert str(by_name.loc["y", "formula"]) in ("", "nan", "None")


def test_request_page_shows_formula_posture(home):
    store.create_study("formulademo", spec_from_dict(FORMULA_SPEC))
    at = boot()
    select_study(at, "formulademo")
    goto(at, "Request candidates")
    no_exception(at)
    text = all_text(at)
    assert "Formula responses" in text
    assert "cost" in text


def test_ingest_help_mentions_formula_recompute(home):
    make_study()
    at = boot()
    goto(at, "Ingest results")
    no_exception(at)
    assert "formula" in widget_help(at)["ingest-csv"].lower()


def test_workflow_splash_mentions_formula_responses(home):
    at = boot()
    goto(at, "Workflow")
    no_exception(at)
    # NB: assert on the phrase, not the bare word — the app name "FormuLab"
    # contains "formula" as a substring and would make the check vacuous.
    assert "formula response" in all_text(at).lower()


# --------------------------------------------------------------------------
# Sensitivity page (M5 mockup 5): every response x every input, free axes
# --------------------------------------------------------------------------


SENS_SPEC = {
    "name": "sensdemo",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
        {"name": "supplier", "levels": ["A", "B"]},
    ],
    "responses": [
        {"name": "y", "direction": "maximize"},
        {"name": "loss", "direction": "minimize", "role": "monitor"},
    ],
}

SENS_ONE_CONT_SPEC = {
    "name": "sensone",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "supplier", "levels": ["A", "B"]},
    ],
    "responses": [{"name": "y", "direction": "maximize"}],
}


def _sens_runs():
    return [
        Run(
            run_id=f"r{i}",
            values={"x1": float(i), "x2": float(9 - i),
                    "supplier": "A" if i % 2 == 0 else "B"},
            responses={"y": float(i), "loss": float(9 - i)},
        )
        for i in range(6)
    ]


def test_sensitivity_page_onboarding_when_no_studies(home):
    at = boot()
    goto(at, "Analyze")
    no_exception(at)
    assert "no studies yet" in all_text(at).lower()


def test_sensitivity_page_empty_without_runs(home):
    store.create_study("sensdemo", spec_from_dict(SENS_SPEC))
    at = boot()
    select_study(at, "sensdemo")
    goto(at, "Analyze")
    no_exception(at)
    assert "no runs yet" in all_text(at).lower()


def test_sensitivity_page_is_readonly_for_archived_study(home):
    store.create_study("sensdemo", spec_from_dict(SENS_SPEC))
    store.archive_study("sensdemo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    select_study(at, "sensdemo")
    goto(at, "Analyze")
    no_exception(at)
    assert "archived" in all_text(at).lower()


def test_sensitivity_page_selector_lists_every_response(home):
    # Chris 2026-12-10: the view serves ALL responses regardless of role
    store.create_study("sensdemo", spec_from_dict(SENS_SPEC))
    store.append_runs("sensdemo", _sens_runs())
    at = boot()
    select_study(at, "sensdemo")
    goto(at, "Analyze")
    no_exception(at)
    options = list(at.get_by_key("sens-response").proto.options)
    assert set(options) >= {"y", "loss"}


def test_sensitivity_page_monitor_response_selectable(home):
    store.create_study("sensdemo", spec_from_dict(SENS_SPEC))
    store.append_runs("sensdemo", _sens_runs())
    at = boot()
    select_study(at, "sensdemo")
    goto(at, "Analyze")
    at.get_by_key("sens-response").set_value("loss")
    at.run(timeout=300)
    no_exception(at)
    assert at.get_by_key("sens-response").value == "loss"


def test_sensitivity_page_interaction_needs_two_continuous(home):
    store.create_study("sensone", spec_from_dict(SENS_ONE_CONT_SPEC))
    store.append_runs("sensone", [
        Run(run_id=f"r{i}", values={"x1": float(i), "supplier": "A" if i % 2 == 0 else "B"},
            responses={"y": float(i % 3)})
        for i in range(6)
    ])
    at = boot()
    select_study(at, "sensone")
    goto(at, "Analyze")
    no_exception(at)
    assert "needs 2+ continuous" in all_text(at).lower()
    assert "sens-x" not in widget_help(at)


# --------------------------------------------------------------------------
# Iteration history page (M5)
# --------------------------------------------------------------------------


def _it_record(i: int, cv: dict | None = None) -> dict:
    """A minimal optimize iteration record for page tests."""
    rec = {
        "iteration": i,
        "timestamp": f"2026-12-10T1{ i:02d}:00:00+00:00",
        "model": "gp",
        "seed": 0,
        "n_runs": 25,
        "best_observed": {"y": float(i)},
    }
    if cv is not None:
        rec["cv_r2"] = cv
    return rec


def test_iterations_page_lists_records_with_cv_r2(home):
    make_study()
    store.append_iteration("demo", _it_record(1, {"y": 0.91}))
    store.append_iteration("demo", _it_record(2, {"y": 0.95}))
    at = boot()
    at = goto(at, "Iterations")
    no_exception(at)
    tables = [e.value for e in at.dataframe]
    rec_table = next(t for t in tables if isinstance(t, pd.DataFrame))
    assert len(rec_table) == 2
    assert "cv_r2::y" in rec_table.columns
    assert list(rec_table["cv_r2::y"]) == [0.91, 0.95]


def test_iterations_page_empty_state(home):
    make_study()
    at = boot()
    at = goto(at, "Iterations")
    no_exception(at)
    assert "No iterations yet" in all_text(at)


def test_iterations_page_onboarding_when_no_studies(home):
    at = boot()
    at = goto(at, "Iterations")
    no_exception(at)
    assert "No studies yet" in all_text(at)


def test_iterations_page_archived_readonly(home):
    make_study()
    store.append_iteration("demo", _it_record(1, {"y": 0.5}))
    store.archive_study("demo")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    at = goto(at, "Iterations")
    no_exception(at)
    assert "archived" in all_text(at).lower()


def test_iterations_page_handles_legacy_records_without_cv_r2(home):
    make_study()
    store.append_iteration("demo", _it_record(1))  # no cv_r2 key
    at = boot()
    at = goto(at, "Iterations")
    no_exception(at)
    assert "No CV R" in all_text(at) or "cv_r2" in all_text(at).lower()


# --------------------------------------------------------------------------
# candidate comparison table with inputs + study lifecycle cleanup
# (Chris, 2026-12-15: the predicted summary must survive leaving the app;
# archived studies leave the dropdown by default; studies can be deleted)
# --------------------------------------------------------------------------


def _values_batch_record(*cands):
    """Iteration record whose candidates carry input values (like the CLI)."""
    return {
        "iteration": 1,
        "candidates": [
            {"run_id": rid, "kind": kind, "score": score,
             "values": {"x1": 1.0 + float(i), "x2": 0.5 * float(i)},
             "predicted": {r: [m, s] for r, (m, s) in pred.items()}}
            for i, (rid, kind, score, pred) in enumerate(cands)
        ],
    }


def test_response_profiles_table_shows_input_columns_by_default(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _values_batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)}),
        ("c2", "exploratory", 0.4, {"y": (30.0, 3.0)}),
    ))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    summary_df = _profile_summary(at)
    assert list(summary_df.columns) == ["generation", "run_id", "kind", "score", "x1", "x2", "y ↑"]
    assert summary_df["x1"].tolist() == [1.0, 2.0]
    assert summary_df["x2"].tolist() == [0.0, 0.5]


def test_response_profiles_input_columns_toggle_hides_them(home):
    make_study()
    seed_runs()
    store.append_iteration("demo", _values_batch_record(
        ("c1", "optimal", 0.9, {"y": (50.0, 2.0)})))
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    at.get_by_key("resp-profile-show-inputs").uncheck()
    at.run(timeout=300)
    no_exception(at)
    summary_df = _profile_summary(at)
    assert list(summary_df.columns) == ["generation", "run_id", "kind", "score", "y ↑"]


def test_predicted_summary_survives_leaving_the_app(home):
    """Chris, 2026-12-15: generate candidates, leave the app (fresh session
    state), come back — the comparison table with inputs must still be there,
    rebuilt from the persisted iteration audit trail."""
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    # leave: a brand-new AppTest has empty session state
    at2 = boot()
    select_study(at2, "demo")
    goto(at2, "Analyze")
    no_exception(at2)
    summary_df = _profile_summary(at2)
    assert len(summary_df) == 3  # default req-n = 3
    assert "x1" in summary_df.columns


def test_archived_study_hidden_from_dropdown_by_default(home):
    make_study("demo")
    make_study("old")
    store.archive_study("old")
    at = boot()
    no_exception(at)
    assert at.get_by_key("study-select").options == ["demo"]


def test_show_archived_checkbox_reveals_archived_study(home):
    make_study("demo")
    make_study("old")
    store.archive_study("old")
    at = boot()
    at.get_by_key("show-archived-studies").check()
    at.run(timeout=300)
    no_exception(at)
    assert at.get_by_key("study-select").options == ["demo", "old"]


def test_delete_study_two_step_confirmation(home):
    make_study("demo")
    make_study("old")
    at = boot()
    select_study(at, "demo")
    at.get_by_key("delete-study").click()
    at.run(timeout=300)
    no_exception(at)
    # first click only arms the confirmation; nothing is deleted yet
    assert [s.name for s in store.list_studies()] == ["demo", "old"]
    at.get_by_key("confirm-delete-study").click()
    at.run(timeout=300)
    no_exception(at)
    assert [s.name for s in store.list_studies()] == ["old"]
    assert any("demo" in str(e.value) for e in at.success)


def test_delete_study_cancel_keeps_it(home):
    make_study("demo")
    at = boot()
    select_study(at, "demo")
    at.get_by_key("delete-study").click()
    at.run(timeout=300)
    no_exception(at)
    at.get_by_key("cancel-delete-study").click()
    at.run(timeout=300)
    no_exception(at)
    assert [s.name for s in store.list_studies()] == ["demo"]


def test_theme_config_dense_dashboard():
    """P0 (UI/UX overhaul): the app ships the dense-dashboard theme config.

    Theming lives in .streamlit/config.toml only — never injected CSS
    (developing-with-streamlit skill, design.md). This pins the contract:
    compact padding, dual-mode primary colors, chart palette via config.
    """
    import tomllib

    cfg_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    assert cfg_path.exists(), "missing .streamlit/config.toml (P0 theme config)"
    cfg = tomllib.loads(cfg_path.read_text())
    theme = cfg["theme"]
    assert theme["baseFontSize"] == 14
    assert theme["paddingTop"] == "0.5rem"
    assert theme["paddingBottom"] == "3rem"
    assert theme["light"]["primaryColor"] == "#1D4ED8"
    assert theme["dark"]["primaryColor"] == "#2563EB"
    assert len(theme["light"]["chartCategoricalColors"]) >= 8
    assert "chartCategoricalColors" in theme["dark"]


# --------------------------------------------------------------------------
# nav shell — grouped edgeless-button navigation (UI/UX overhaul P1, variant C)
# --------------------------------------------------------------------------


def test_nav_renders_grouped_edgeless_buttons(home):
    """Chris 2026-12-17: edgeless button nav replacing the sidebar radio,
    grouped into STUDY / LOOP / ANALYSIS sections; active page outlined.

    Contract pinned here: one button per page keyed ``nav-btn-<page>``,
    group labels visible, and the old ``nav-page`` radio widget is gone
    (navigation state moves to plain session_state).
    """
    at = boot()
    no_exception(at)
    for page in PAGES:
        assert at.get_by_key(f"nav-btn-{page}") is not None, f"missing nav button for {page!r}"
    with pytest.raises(KeyError):
        at.get_by_key("nav-page")  # radio widget removed in P1
    text = all_text(at)
    for group in ("STUDY", "LOOP", "ANALYSIS"):
        assert group in text, f"nav group label {group!r} missing"


def test_nav_button_click_navigates(home):
    make_study()
    at = boot()
    no_exception(at)
    assert at.session_state["nav-page"] == "Workflow"
    at.get_by_key("nav-btn-Data").click()
    at.run(timeout=300)
    assert at.session_state["nav-page"] == "Data"
    no_exception(at)


# --------------------------------------------------------------------------- #
# P2 (2026-12-17): Analyze tab consolidation + loop progress strip
# --------------------------------------------------------------------------- #

def _summary(**kw) -> store.StudySummary:
    defaults = {"name": "demo", "archived": False, "n_runs": 0, "n_failed": 0,
                "n_pending": 0, "n_iterations": 0, "n_ingests": 0}
    defaults.update(kw)
    return store.StudySummary(**defaults)


def test_analyze_page_renders_five_tabs(home):
    """P2 (concept 6): the analysis pages become tabs of one page.

    Model performance (2026-12-17) joins as the fifth tab.
    """
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert [t.label for t in at.tabs] == [
        "Correlations", "Response profiles", "Pareto front", "Sensitivity",
        "Model performance",
    ]


def test_analyze_charts_render_with_content_width(home, monkeypatch):
    # Chris 2026-12-17 feedback: the response charts made the main area
    # horizontally scrollable. Under width="stretch" the frontend forces
    # nested-composition plot areas to container width and vega axis
    # decorations overflow on top. Every altair chart must render with
    # width="content" so the bounded explicit widths in viz decide the size.
    import streamlit

    calls = []
    monkeypatch.setattr(
        streamlit, "altair_chart", lambda spec, **kw: calls.append(kw.get("width"))
    )
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert calls, "expected altair charts on the Analyze page"
    assert all(w == "content" for w in calls)


# --------------------------------------------------------------------------- #
# Model performance panel (2026-12-17)
# --------------------------------------------------------------------------- #

def _mp_health_dfs(at: AppTest) -> list[pd.DataFrame]:
    return [e.value for e in at.dataframe
            if isinstance(e.value, pd.DataFrame)
            and {"Response", "Latest CV R²", "Δ vs previous", "Band"}
            <= set(e.value.columns)]


def _mp_ard_dfs(at: AppTest) -> list[pd.DataFrame]:
    return [e.value for e in at.dataframe
            if isinstance(e.value, pd.DataFrame)
            and {"Response", "Predictor", "Length scale", "Relevance", "At bound"}
            <= set(e.value.columns)]


def test_model_performance_tab_health_and_ard_tables(home):
    make_study()
    # Iteration 1: healthy GP fit; iteration 2: degraded CV R² with two
    # length scales pinned at the ARD bounds (1e-2, 1e2).
    store.append_iteration("demo", {"iteration": 1, "cv_r2": {"y": 0.9},
                                    "theta": {"y": [0.0, 0.0, 0.0, -9.21]}})
    store.append_iteration("demo", {"iteration": 2, "cv_r2": {"y": 0.4},
                                    "theta": {"y": [0.0, math.log(1e-2),
                                                    math.log(1e2), -9.21]}})
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    assert "Model performance" in [t.label for t in at.tabs]
    # Health table: latest CV R² from the newest record, delta + band
    health = _mp_health_dfs(at)
    assert len(health) == 1
    h = health[0]
    assert h.iloc[0]["Response"] == "y"
    assert h.iloc[0]["Latest CV R²"] == pytest.approx(0.4)
    assert h.iloc[0]["Δ vs previous"] == pytest.approx(-0.5)
    assert h.iloc[0]["Band"] == "red"
    # ARD table: latest recorded theta; bound-pinned length scales flagged
    ard = _mp_ard_dfs(at)
    assert len(ard) == 1
    a = ard[0]
    assert list(a["Predictor"]) == ["x1", "x2"]
    assert a["Length scale"].iloc[0] == pytest.approx(1e-2)
    assert a["Length scale"].iloc[1] == pytest.approx(1e2)
    assert list(a["At bound"]) == ["lower", "upper"]
    assert a["Relevance"].sum() == pytest.approx(1.0)
    # Band-count caption pins the threshold convention
    captions = [c.value for c in at.caption]
    assert any("Band counts" in c and "1 red" in c for c in captions)


def test_model_performance_tab_empty_state(home):
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    captions = [c.value for c in at.caption]
    assert any("No iterations recorded yet" in c for c in captions)


def test_model_performance_tab_rf_theta_fallback(home):
    # RF members carry no theta: the audit record's theta map is empty, so
    # the ARD section falls back to a caption while the health table lives.
    make_study()
    store.append_iteration("demo", {"iteration": 1, "cv_r2": {"y": 0.9},
                                    "theta": {}})
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    captions = [c.value for c in at.caption]
    assert any("No GP length scales recorded" in c for c in captions)
    assert len(_mp_health_dfs(at)) == 1


def test_model_performance_tab_ard_uses_latest_nonempty_theta(home):
    # A GP iteration followed by a theta-empty (RF-style) iteration: the ARD
    # view reflects the most recent recorded GP fit, not the empty newest.
    make_study()
    store.append_iteration("demo", {"iteration": 1, "cv_r2": {"y": 0.5},
                                    "theta": {"y": [0.0, 0.0, 0.0, -9.21]}})
    store.append_iteration("demo", {"iteration": 2, "cv_r2": {"y": 0.6},
                                    "theta": {}})
    at = boot()
    select_study(at, "demo")
    goto(at, "Analyze")
    no_exception(at)
    ard = _mp_ard_dfs(at)
    assert len(ard) == 1
    a = ard[0]
    # uniform ls -> even shares (0.5 each for the 2 demo predictors)
    assert all(v == pytest.approx(0.5) for v in a["Relevance"])


def test_loop_strip_states_new_study():
    assert webapp._loop_strip_states(_summary()) == [
        ("Setup", "done"),
        ("Seed data", "current"),
        ("Request candidates", "upcoming"),
        ("Ingest results", "upcoming"),
        ("Analyze", "upcoming"),
    ]


def test_loop_strip_states_after_seed():
    states = webapp._loop_strip_states(_summary(n_runs=3))
    assert states[0] == ("Setup", "done")
    assert states[1] == ("Seed data", "done")
    assert states[2] == ("Request candidates", "current")
    assert all(s == "upcoming" for _, s in states[3:])


def test_loop_strip_states_after_request():
    states = webapp._loop_strip_states(_summary(n_runs=3, n_iterations=1))
    assert states[2] == ("Request candidates", "done")
    assert states[3] == ("Ingest results", "current")
    assert states[4] == ("Analyze", "upcoming")


def test_loop_strip_states_after_ingest():
    states = webapp._loop_strip_states(
        _summary(n_runs=3, n_iterations=1, n_ingests=1))
    assert states[3] == ("Ingest results", "done")
    assert states[4] == ("Analyze", "current")
    assert not any(s == "upcoming" for _, s in states)


def test_loop_strip_states_converged_marks_all_done():
    # identical iterations -> stable convergence streak (patience=3 default)
    iters = [_batch_record() for _ in range(4)]
    states = webapp._loop_strip_states(
        _summary(n_runs=3, n_iterations=4, n_ingests=1), iters)
    assert all(s == "done" for _, s in states)


def test_loop_strip_renders_only_with_a_study(home):
    at = boot()
    assert ":green-badge[" not in all_text(at)  # no study -> no strip
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Data")
    text = all_text(at)
    assert ":green-badge[✓]" in text   # Setup + Seed data done (seed_runs seeds runs)
    assert ":blue-badge[3]" in text    # Request candidates current
    assert ":gray-badge[4]" in text    # Ingest results upcoming


# --------------------------------------------------------------------------
# P3: Overview rebuild — setup summary cards + hero insight cards
# (Chris 2026-12-17: "the overview being a summary of the setup of the study
# … what we could have here in cards are hero correlations, interactions, or
# data related insights that might be helpful at a glance")
# --------------------------------------------------------------------------

def _metrics(at) -> dict[str, str]:
    """st.metric cards keyed by label."""
    return {m.proto.label: m.value for m in at.metric}


def test_overview_setup_cards_counts(home):
    """Setup summary cards: predictor/response counts + sparsity/constraint posture."""
    make_study()  # demo: 2 continuous predictors, 1 response, no groups, no budget
    at = boot()
    select_study(at, "demo")
    goto(at, "Overview")
    no_exception(at)
    cards = _metrics(at)
    assert cards["Predictors"] == "2"
    assert cards["Responses"] == "1"
    assert cards["Sparsity"] == "off"      # no budget -> off
    assert cards["Constraints"] == "0"     # no sum/cardinality groups


def test_overview_setup_cards_sparse_posture(home):
    """Sparsity card reflects the study's budget; constraints card counts groups."""
    store.create_study("sparse_demo", spec_from_dict(SPARSE_SPEC))
    at = boot()
    select_study(at, "sparse_demo")
    goto(at, "Overview")
    no_exception(at)
    cards = _metrics(at)
    assert cards["Sparsity"] == "1"
    assert cards["Constraints"] == "0"


def test_overview_hero_cards_with_runs(home):
    """Hero insight cards light up when runs exist: top correlations,
    top interactions (+ coherence), data insights."""
    make_study()
    seed_runs()  # 6 runs, x1/x2 continuous, y maximize
    at = boot()
    select_study(at, "demo")
    goto(at, "Overview")
    no_exception(at)
    text = all_text(at)
    assert "Top correlations" in text
    assert "Top interactions" in text
    assert "Data insights" in text
    assert "x1 · x2" in text          # the only correlatable pair is listed
    assert "ΔR²" in text              # interaction leaderboard rows
    assert "no missing values" in text  # seeded runs are complete


def test_overview_hero_cards_empty_study(home):
    """No runs -> hero cards collapse to a placeholder; setup cards still render."""
    make_study()
    at = boot()
    select_study(at, "demo")
    goto(at, "Overview")
    no_exception(at)
    text = all_text(at)
    assert "No data yet" in text
    assert "Top correlations" not in text
    cards = _metrics(at)
    assert cards["Predictors"] == "2"


# --------------------------------------------------------------------------
# P4: Request flow — persistent constraint profile + form batching
# (Chris 2026-12-17: "add constraint-profile JSON upload that sticks until
# it's changed"; keep ALL current granularity; one submit -> one rerun)
# --------------------------------------------------------------------------

CONSTRAINTS_PROFILE = '{"name": "tight-x1", "predictor_min": {"x1": 2.0}}'


def test_request_constraints_prefill_from_saved_profile(home):
    """A saved profile pre-fills the Request page textarea + is named in a caption."""
    make_study()
    store.save_constraints("demo", CONSTRAINTS_PROFILE)
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    no_exception(at)
    assert at.get_by_key("req-constraints").value == CONSTRAINTS_PROFILE
    assert "tight-x1" in all_text(at)


def test_request_constraints_stick_across_restart(home):
    """Round-trip exit criterion: saved profile -> applied to request -> survives restart."""
    make_study()
    seed_runs()
    store.save_constraints("demo", CONSTRAINTS_PROFILE)
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    at.get_by_key("req-n").set_value(3)
    at.get_by_key("req-generate").click()
    at.run(timeout=300)
    no_exception(at)
    # the constraint was applied to the request: every candidate honors x1 >= 2
    tables = [e.value for e in at.dataframe]
    cand = next(t for t in tables if isinstance(t, pd.DataFrame) and "x1" in t.columns)
    assert len(cand) == 3
    assert float(cand["x1"].min()) >= 2.0 - 1e-9
    # restart: a fresh session still sees the saved profile
    at2 = boot()
    select_study(at2, "demo")
    goto(at2, "Request candidates")
    no_exception(at2)
    assert at2.get_by_key("req-constraints").value == CONSTRAINTS_PROFILE


def test_request_clear_saved_profile(home):
    """Explicit clear affordance removes the saved profile until changed."""
    make_study()
    store.save_constraints("demo", CONSTRAINTS_PROFILE)
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    no_exception(at)
    at.get_by_key("req-clear-constraints").click()
    at.run(timeout=300)
    no_exception(at)
    assert store.load_constraints("demo") is None
    assert at.get_by_key("req-constraints").value == ""


def test_request_page_widget_inventory(home):
    """Characterization: the Request page exposes every control key + default.

    Safety net for the Option B grouped-card layout refactor (Chris, 2026-12-17:
    "I don't want to lose the granularity and control that we have so far") —
    the layout must not drop, re-key, or re-default any control.
    """
    make_study()
    seed_runs()
    at = boot()
    select_study(at, "demo")
    goto(at, "Request candidates")
    no_exception(at)
    keys = set()
    for coll in (
        at.text_input, at.text_area, at.number_input, at.selectbox,
        at.file_uploader, at.checkbox, at.button, at.form_submit_button,
    ):
        keys.update(w.key for w in coll)
    expected = {
        "req-n", "req-seed", "req-n-explore", "req-model", "req-target",
        "req-weights", "req-constraints", "req-rounding",
        "req-sparsity-explore", "req-no-warm-start",
        "req-sparsity-override", "req-sparsity-budget",
        "req-constraints-upload", "req-generate",
    }
    assert expected <= keys, f"missing Request widgets: {sorted(expected - keys)}"
    # defaults survive the layout refactor
    assert at.get_by_key("req-n").value == 3
    assert at.get_by_key("req-seed").value == 0
    assert at.get_by_key("req-n-explore").value == 0
    assert at.get_by_key("req-sparsity-override").value is False
    assert at.get_by_key("req-no-warm-start").value is False
    assert at.get_by_key("req-sparsity-explore").value == "(inherit from study)"
    assert at.get_by_key("req-target").value == "(auto)"


# --------------------------------------------------------------------------- #
# Post-v1.0.0 feedback round (Chris 2026-12-17): nav grouping + Overview
# constraint legibility
# --------------------------------------------------------------------------- #


def test_nav_groups_place_overview_under_study():
    """Chris: "Let's move the overview to the study section, it's not really
    analysis, it's really about the study." — Overview joins STUDY; the
    ANALYSIS group becomes Analyze-only."""
    groups = {name: [p for p, _ in pages] for name, pages in webapp.NAV_GROUPS}
    assert "Overview" in groups["STUDY"], f"Overview missing from STUDY group: {groups}"
    assert "Overview" not in groups["ANALYSIS"]
    assert groups["ANALYSIS"] == ["Analyze"]


def test_overview_shows_saved_constraint_profile(home):
    """Chris: constraint profiles must be legible on Overview once uploaded
    and remembered for the study."""
    make_study()
    store.save_constraints("demo", CONSTRAINTS_PROFILE)
    at = boot()
    select_study(at, "demo")
    goto(at, "Overview")
    no_exception(at)
    text = all_text(at)
    assert "tight-x1" in text, f"profile name not visible on Overview: {text[:300]}"
