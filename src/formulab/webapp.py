"""FormuLab web UI — Phase 5 (M4), first iteration.

A pure UI layer over the existing engine seams: the CLI's study optimize path
(``formulab.cli._cmd_optimize_study``) and the file store (``formulab.store``).
No new persistence: studies, runs, and the iteration audit trail are exactly
what the CLI writes, so the web UI and CLI stay interchangeable.

Launch::

    streamlit run src/formulab/webapp.py

Widget keys are a stable contract pinned by tests/test_webapp.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile

import pandas as pd
import streamlit as st

from formulab import store
from formulab.cli import _cmd_optimize_study
from formulab.convergence import convergence_report
from formulab.spec import CategoricalSpec, spec_from_dict
from formulab.viz import (
    CoherenceMap,
    _tukey_whisker_ends,
    all_candidate_profiles,
    ard_relevance_frame,
    band_cell_css,
    candidate_profiles,
    cluster_labels,
    coherence_cell_css,
    corr_cell_css,
    correlation_matrix,
    influence_facet_chart,
    input_dependence,
    interaction_coherence,
    interaction_figure,
    interaction_pairs,
    model_performance_frame,
    pareto_figure,
    predictor_covariance_table,
    predictor_response_table,
    profile_summary_frame,
    response_profile_chart,
    response_response_table,
    sensitivity_figure,
    training_by_response,
)

PAGES = ["Workflow", "Overview", "New study", "Seed data", "Data", "Iterations", "Analyze", "Request candidates", "Ingest results"]

# UI/UX overhaul P1 (2026-12-17): grouped edgeless-button navigation.
# Inactive pages render as type="tertiary" buttons (edgeless); the active
# page renders type="secondary" (outlined) — Chris's nav decision. Groups
# teach the workflow structure: Study -> Loop -> Analysis.
NAV_GROUPS = [
    ("STUDY", [("Workflow", "menu_book"), ("New study", "add_circle"), ("Seed data", "grid_on"), ("Overview", "dashboard")]),
    ("LOOP", [("Data", "table_chart"), ("Request candidates", "target"), ("Iterations", "history"), ("Ingest results", "upload_file")]),
    ("ANALYSIS", [("Analyze", "query_stats")]),
]
NAV_HELP = {
    "Workflow": "How FormuLab works: the setup → seed → request → ingest loop.",
    "New study": "Define a new study: predictors, responses, roles, constraints.",
    "Seed data": "Bootstrap the loop with initial observations.",
    "Data": "Browse and inspect the study's observation table.",
    "Request candidates": "Ask the surrogate for the next batch of experiment points.",
    "Iterations": "Per-iteration model performance and run records.",
    "Ingest results": "Record new observations and advance the loop.",
    "Overview": "Study health at a glance.",
    "Analyze": "Correlation structure, response profiles, Pareto front, sensitivity — tabbed.",
}


def _render_nav() -> str:
    """Render the grouped sidebar nav and return the selected page.

    Variant C (approved 2026-12-17): edgeless buttons grouped into
    STUDY / LOOP / ANALYSIS sections; the active page is outlined.
    Navigation state lives in ``session_state["nav-page"]`` (the old
    radio widget is gone; tests drive nav via that key).
    """
    st.session_state.setdefault("nav-page", PAGES[0])
    current = st.session_state["nav-page"]
    if current not in PAGES:
        current = st.session_state["nav-page"] = PAGES[0]
    for group, pages in NAV_GROUPS:
        st.sidebar.caption(group)
        for name, icon in pages:
            if st.sidebar.button(
                f":material/{icon}: {name}",
                key=f"nav-btn-{name}",
                type="secondary" if name == current else "tertiary",
                use_container_width=True,
                help=NAV_HELP[name],
            ):
                st.session_state["nav-page"] = name
                st.rerun()
    return st.session_state["nav-page"]


def _loop_strip_states(summary, iterations=None) -> list[tuple[str, str]]:
    """Loop progress derived from study state (P2, concept 2).

    Setup: done as soon as a study exists. Seed data: done once runs exist.
    Request candidates: done once an iteration record exists. Ingest results:
    done once an ingest has been recorded. Analyze: done once the surrogate
    has converged (stable streak). Before convergence exactly one step is
    "current"; once converged every step is done.
    """
    converged = bool(convergence_report(iterations or []).stable)
    flags = {
        "Setup": True,
        "Seed data": summary.n_runs > 0,
        "Request candidates": summary.n_iterations > 0,
        "Ingest results": summary.n_ingests > 0,
        "Analyze": converged,
    }
    states: list[tuple[str, str]] = []
    current_assigned = False
    for step in ("Setup", "Seed data", "Request candidates", "Ingest results", "Analyze"):
        if flags[step]:
            states.append((step, "done"))
        elif not current_assigned and not converged:
            states.append((step, "current"))
            current_assigned = True
        else:
            states.append((step, "upcoming"))
    return states


def _render_loop_strip(states: list[tuple[str, str]]) -> None:
    """Render the loop progress strip; badge directives render as colored pills."""
    parts = []
    for i, (label, state) in enumerate(states, 1):
        if state == "done":
            badge = ":green-badge[✓]"
        elif state == "current":
            badge = f":blue-badge[{i}]"
        else:
            badge = f":gray-badge[{i}]"
        parts.append(f"**{label}** {badge}")
    st.markdown(" → ".join(parts))


def _page_analyze(summary) -> None:
    """P2 (concept 6): the analysis pages are tabs of one page.

    Tab content is unchanged — this is purely a navigation consolidation.
    Model performance (2026-12-17) joined as the fifth tab.
    """
    t_corr, t_profiles, t_pareto, t_sens, t_mp = st.tabs(
        ["Correlations", "Response profiles", "Pareto front", "Sensitivity",
         "Model performance"]
    )
    with t_corr:
        _page_correlations(summary)
    with t_profiles:
        _page_response_profiles(summary)
    with t_pareto:
        _page_pareto(summary)
    with t_sens:
        _page_sensitivity(summary)
    with t_mp:
        _tab_model_performance(summary)


def _tab_model_performance(summary) -> None:
    """Model performance panel (2026-12-17).

    Latest CV R² per response from the iteration audit trail (threshold bands
    green/yellow/red, the correlation-table convention) plus an ARD length-scale
    relevance view turning the fitted GP thetas — and their ConvergenceWarnings
    — into a legible table.
    """
    if summary is None:
        _no_studies()
        return
    iters = store.iterations(summary.name)
    if not iters:
        st.caption("No iterations recorded yet — run the loop to populate model performance.")
        return
    frame = model_performance_frame(iters)
    if frame.empty:
        st.caption("No CV R² recorded yet for this study's responses.")
    else:
        counts = frame["Band"].value_counts()
        st.caption(
            f"Band counts: {int(counts.get('green', 0))} green (≥ 0.8) · "
            f"{int(counts.get('yellow', 0))} yellow (0.5–0.8) · "
            f"{int(counts.get('red', 0))} red (< 0.5) · "
            "Δ = latest − previous iteration"
        )
        st.dataframe(frame.style.map(band_cell_css, subset=["Band"]),
                     width="stretch", hide_index=True)
    theta_map = _latest_theta_map(iters)
    if not theta_map:
        st.caption("No GP length scales recorded for this study — the ARD relevance view needs at least one GP fit.")
        return
    spec = store.load_spec(summary.name)
    st.dataframe(ard_relevance_frame(theta_map, list(spec.predictor_names)),
                 width="stretch", hide_index=True)
    st.caption(
        "ARD relevance = share of inverse length scales per response — a short length scale means that dimension matters more. "
        "'At bound' flags scales pinned at the (1e-2, 1e2) kernel bounds: the ConvergenceWarning made legible."
    )


def _latest_theta_map(iters: list[dict]) -> dict:
    """The most recent non-empty recorded theta map (newest-first scan)."""
    for rec in reversed(iters):
        theta = rec.get("theta") or {}
        if theta:
            return theta
    return {}


MODELS = ["gp", "ensemble", "ensemble+rf"]

# Syntax/format help copy (pinned by tests/test_webapp.py::test_every_input_widget_has_a_help_tooltip)
HELP_SPEC = (
    'StudySpec JSON: {"name": str, '
    '"predictors": [{"name": str, "min": float, "max": float, "units"?: str} | '
    '{"name": str, "levels": [str, ...], "ordered"?: bool}], '
    '"responses": [{"name": str, "direction"?: "maximize"|"minimize"|"target", '
    '"role"?: "optimize"|"monitor", "weight"?: float, "target"?: float, "band"?: float, '
    '"formula"?: str}], '
    '"sum_groups"?: [{"name": str, "members": [str, ...], "cap": float}], '
    '"sparsity_budget"?: int, "sparsity_explore"?: bool, '
    '"cardinality_groups"?: [{"name": str, "members": [str, ...], "min_active"?: int, "max_active"?: int}]. '
    "Continuous predictors need min/max; categorical need levels; responses need a name. "
    'A response with a "formula" (e.g. "2*x1 + 3*x2") is computed exactly from continuous '
    "predictors — no GP, zero uncertainty — and enters acquisition as an exact direction."
)
HELP_CARD_GROUPS = (
    'Cardinality groups JSON: [{"name": str, "members": [str, ...], '
    '"min_active"?: int, "max_active"?: int}] — each group bounds how many of its '
    "member predictors may be active (≠ their off-value): max_active = at most N, "
    "min_active = at least N, both set = exactly N. Groups combine conjunctively "
    "with the sparsity budget; jointly-infeasible combinations are rejected."
)
HELP_SEED_CSV = (
    "Seed CSV: one row per run. Must contain every predictor column from the study spec; "
    "response columns are optional (empty cells mark the run failed); a run_id column is "
    "optional — ids are generated as s00000, s00001, ... when absent. Extra columns are ignored."
)
HELP_INGEST_CSV = (
    "Results CSV must include a run_id column matching requested candidates. Predictor columns "
    "are optional (filled from study history); empty response cells mark the run failed. "
    "Formula response cells are recomputed exactly from the predictor columns at ingest — "
    "supplied values for them are overwritten."
)
HELP_WEIGHTS = (
    "Comma-separated name=value pairs overriding response weights for multi-objective scoring, "
    'e.g. yield=2,stability=1. Unknown response names raise an error.'
)
HELP_CONSTRAINTS = (
    'Constraint profile JSON: {"name": str, "predictor_min": {predictor: value}, '
    '"predictor_max": {predictor: value}, "group_max": {group: cap}, '
    '"response_min": {response: value}, "response_max": {response: value}} — every map is '
    "optional; unknown predictor/group names raise an error."
)
HELP_ROUNDING = (
    'JSON dict of predictor -> practical increment, e.g. {"temp": 5.0} snaps candidates to '
    "lab-feasible increments."
)
HELP_MODEL = (
    "gp = Gaussian process per response (ARD Matérn-5/2, warm-startable). "
    "ensemble = GP ensemble. ensemble+rf = ensemble including a random-forest member."
)
HELP_TARGET = (
    "Response that drives the acquisition. (auto) = first optimize-role response; multiple "
    "optimize responses are combined via their weights."
)


def main() -> None:
    st.set_page_config(page_title="FormuLab", layout="wide")

    # Flash messages survive the st.rerun() that follows a store mutation.
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    st.sidebar.title("FormuLab")
    _inject_nav_css()
    selected = _render_study_controls()
    page = _render_nav()

    # P2 (concept 2): the loop progress strip sits above every page's content
    # whenever a study is selected; its states derive from the study's store data.
    if selected is not None:
        _render_loop_strip(_loop_strip_states(selected, store.iterations(selected.name)))

    if page == "Workflow":
        _page_workflow()
    elif page == "New study":
        _page_new_study()
    elif page == "Overview":
        _page_overview(selected)
    elif page == "Seed data":
        _page_seed(selected)
    elif page == "Data":
        _page_data(selected)
    elif page == "Iterations":
        _page_iterations(selected)
    elif page == "Analyze":
        _page_analyze(selected)
    elif page == "Request candidates":
        _page_request(selected)
    elif page == "Ingest results":
        _page_ingest(selected)


def _inject_nav_css() -> None:
    """Left-justify the nav-pane button text (Chris, 2026-12-17).

    Streamlit centers button labels and offers no theme-config option for
    alignment, so this is a narrowly scoped CSS exception to the config-only
    theming rule — sidebar buttons only, nothing else touched.
    """
    st.markdown(
        """<style>
        [data-testid="stSidebar"] button[kind="tertiary"],
        [data-testid="stSidebar"] button[kind="tertiary"] *,
        [data-testid="stSidebar"] button[kind="secondary"],
        [data-testid="stSidebar"] button[kind="secondary"] * {
            justify-content: flex-start !important;
            text-align: left !important;
        }
        </style>""",
        unsafe_allow_html=True,
    )


def _render_study_controls():
    """Study selector + archive/delete actions pinned to the TOP of the pane
    (Chris, 2026-12-17: above the nav; archive and delete side by side).
    Returns the selected study, or None when nothing is selectable.
    """
    studies = store.list_studies()
    if not studies:
        return None
    # archived studies leave the dropdown by default (Chris, 2026-12-15):
    # the list was getting long and messy; the checkbox reveals them again
    show_archived = st.sidebar.checkbox(
        "Show archived",
        value=False,
        key="show-archived-studies",
        help="Archived studies are hidden from the Study dropdown by default; "
        "check this to reveal them (they stay read-only).",
    )
    visible = [s for s in studies if show_archived or not s.archived]
    if not visible:
        return None
    names = [s.name for s in visible]
    chosen = st.sidebar.selectbox("Study", names, key="study-select")
    selected = next(s for s in visible if s.name == chosen)
    if selected.archived:
        st.sidebar.warning(f"Study {selected.name!r} is archived — read-only.")
    _render_study_actions(selected)
    return selected


def _render_study_actions(selected) -> None:
    """Archive / Delete actions for the selected study (Chris, 2026-12-17:
    side by side at the top of the pane). Delete stays two-step
    (Chris, 2026-12-15): the first click only arms the confirmation; nothing
    is removed until Confirm. Deleting clears the study-select widget state
    so the dropdown re-initializes from the remaining studies. Widget keys
    are unchanged so existing tests and session state keep working."""
    pending = st.session_state.get("pending-delete-study")
    if pending == selected.name:
        st.sidebar.warning(
            f"Permanently delete study {selected.name!r}? This cannot be undone."
        )
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Confirm delete", key="confirm-delete-study", type="primary"):
            store.delete_study(selected.name)
            st.session_state.pop("pending-delete-study", None)
            st.session_state.pop("study-select", None)
            st.session_state["flash"] = f"Deleted study {selected.name!r}"
            st.rerun()
        if c2.button("Cancel", key="cancel-delete-study"):
            st.session_state.pop("pending-delete-study", None)
            st.rerun()
        return
    if selected.archived:
        # archived studies are read-only: no Archive button; Delete still allowed
        if st.sidebar.button("Delete study", key="delete-study"):
            st.session_state["pending-delete-study"] = selected.name
            st.rerun()
        return
    c1, c2 = st.sidebar.columns(2)
    if c1.button("Archive study", key="archive-study"):
        store.archive_study(selected.name)
        st.session_state["flash"] = f"Archived study {selected.name!r}"
        st.rerun()
    if c2.button("Delete study", key="delete-study"):
        st.session_state["pending-delete-study"] = selected.name
        st.rerun()


def _no_studies() -> None:
    st.info("No studies yet — create one on the **New study** page.")


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #


def _page_workflow() -> None:
    st.header("Workflow")
    st.caption(
        "FormuLab closes the loop between your experiment space and the surrogate model. "
        "The cycle below repeats until the convergence report says **stable**."
    )
    steps = [
        ("1. New study", "Define the experiment space: predictor bounds/levels, response directions, optional computed formula responses, optional sum-group caps. Upload a spec JSON or paste one."),
        ("2. Seed data", "Load your initial dataset — a CSV with one row per historical run. Run ids are generated (or taken from the file) and every row is validated against the spec."),
        ("3. Request candidates", "The engine fits a surrogate (GP or ensemble) and proposes the next batch: optimal + optional exploratory points. Download the batch CSV."),
        ("4. Run in the lab", "Execute the batch and record outcomes — including failures (empty response cells are kept for the audit trail)."),
        ("5. Ingest results", "Upload results matched by run_id. Superseded runs are retained; the effective view is last-wins."),
        ("6. Overview", "Watch convergence: best observed, stability streak, trajectory. Repeat 3–5 until stable."),
    ]
    for title, body in steps:
        st.markdown(f"**{title}** — {body}")
    st.caption("Every input on every page carries a help tooltip (?) with its exact syntax.")
    if not store.list_studies():
        _no_studies()


def _page_new_study() -> None:
    st.header("New study")
    name = st.text_input(
        "Study name",
        key="new-study-name",
        help="Unique key for this study (no path separators). Used as the store directory name.",
    )
    uploaded = st.file_uploader(
        "Spec JSON file",
        type=["json"],
        key="new-study-spec-file",
        help="Upload a StudySpec JSON file. Shape: " + HELP_SPEC,
    )
    spec_text = st.text_area(
        "Spec JSON",
        key="new-study-spec",
        height=240,
        help="Paste a StudySpec JSON document. Shape: " + HELP_SPEC,
    )
    if uploaded is not None:
        spec_text = uploaded.getvalue().decode("utf-8")

    st.subheader("Sparsity & cardinality (optional)")
    sparsity_on = st.checkbox(
        "Limit active predictors per proposal (sparsity budget)",
        value=False,
        key="new-study-sparsity-on",
        help="At most N predictors may be active (≠ their off-value) in every proposed "
        "point. Off-values default to the predictor minimum / first categorical level.",
    )
    sparsity_budget = st.number_input(
        "Sparsity budget (max active predictors)",
        min_value=1,
        value=1,
        key="new-study-sparsity-budget",
        disabled=not sparsity_on,
        help="At most N active predictors per proposed point. Enable the checkbox above.",
    )
    card_groups_text = st.text_area(
        "Cardinality groups JSON (optional)",
        value="",
        key="new-study-card-groups",
        height=96,
        help=HELP_CARD_GROUPS,
    )

    if st.button("Create study", key="create-study", type="primary"):
        if not name.strip():
            st.error("Study name is required.")
            return
        try:
            spec_dict = json.loads(spec_text)
            if sparsity_on:
                spec_dict["sparsity_budget"] = int(sparsity_budget)
            if card_groups_text.strip():
                spec_dict["cardinality_groups"] = json.loads(card_groups_text)
            spec = spec_from_dict(spec_dict)
            path = store.create_study(name.strip(), spec)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Could not create study: {exc}")
            return
        st.session_state["flash"] = f"Created study {name.strip()!r} at {path}"
        st.rerun()


def _render_setup_cards(spec) -> None:
    """P3: setup summary cards — the study's setup at a glance (Chris, 2026-12-17)."""
    n_cat = sum(1 for p in spec.predictors if isinstance(p, CategoricalSpec))
    n_cont = len(spec.predictors) - n_cat
    n_opt = sum(1 for r in spec.responses if r.role == "optimize")
    n_mon = len(spec.responses) - n_opt
    n_formula = sum(1 for r in spec.responses if r.formula)
    n_groups = len(spec.sum_groups) + len(spec.cardinality_groups)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predictors", len(spec.predictors),
              help=f"{n_cont} continuous · {n_cat} categorical")
    resp_help = f"{n_opt} optimize · {n_mon} monitor"
    if n_formula:
        resp_help += f" · {n_formula} formula"
    c2.metric("Responses", len(spec.responses), help=resp_help)
    c3.metric("Sparsity",
              str(spec.sparsity_budget) if spec.sparsity_budget is not None else "off",
              help="exploratory picks follow the budget" if spec.sparsity_explore else "dense")
    c4.metric("Constraints", n_groups, help="bounded-sum + cardinality groups")


def _top_corr_lines(spec, frame, k: int = 3) -> list[str]:
    """Top-k predictor pairs by |r| — hero-correlation at-a-glance lines."""
    names, R = correlation_matrix(spec, frame)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((abs(R[i, j]), names[i], names[j], R[i, j]))
    pairs.sort(key=lambda t: -t[0])
    return [f"`{a} · {b}`  {r:+.2f}" for _, a, b, r in pairs[:k]]


def _top_interaction_lines(spec, frame, k: int = 3) -> list[str]:
    """Top-k interaction pairs (ΔR²) for the primary optimizer response, with coherence."""
    resp = next((r.name for r in spec.responses if r.role == "optimize"),
                spec.responses[0].name if spec.responses else None)
    if resp is None:
        return []
    pairs = interaction_pairs(spec, frame, resp, k=k)
    coh = interaction_coherence(spec, frame, k=k)
    lines = []
    for pr in pairs:
        a, b = pr.pair
        c = coh.get((a, b))
        coh_txt = f"{round(c * coh.n_responses)}/{coh.n_responses}" if c is not None else "—"
        lines.append(f"`{a} · {b}`  ΔR² {pr.dr2:.2f} · coherence {coh_txt}")
    return lines


def _data_insight_lines(spec, frame) -> list[str]:
    """Missingness + Tukey outlier counts — the data-quality hero card."""
    miss = {c: int(n) for c, n in frame.isna().sum().items() if int(n) > 0}
    miss_txt = "no missing values" if not miss else ", ".join(f"{c}: {n}" for c, n in miss.items())
    lines = [f"Missing: {miss_txt}"]
    outlier_counts = []
    for r in spec.responses:
        if r.role != "optimize" or r.name not in frame.columns:
            continue
        vals = frame[r.name].dropna().to_numpy(dtype=float)
        if vals.size < 4:
            continue
        lo, hi = _tukey_whisker_ends(vals)
        n_out = int(((vals < lo) | (vals > hi)).sum())
        if n_out:
            outlier_counts.append((r.name, n_out))
    outlier_counts.sort(key=lambda t: -t[1])
    if outlier_counts:
        lines.append("Tukey outliers: " + ", ".join(f"{n}: {c}" for n, c in outlier_counts[:3]))
    else:
        lines.append("Tukey outliers: none")
    return lines


def _render_hero_cards(spec, frame) -> None:
    """P3: hero insight cards — correlations, interactions, data insights."""
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown("**Top correlations**")
        lines = _top_corr_lines(spec, frame)
        st.markdown("\n\n".join(lines) if lines else "_No correlatable predictors._")
    with h2:
        st.markdown("**Top interactions**")
        lines = _top_interaction_lines(spec, frame)
        st.markdown("\n\n".join(lines) if lines else "_No interaction signal._")
    with h3:
        st.markdown("**Data insights**")
        st.markdown("\n\n".join(_data_insight_lines(spec, frame)))


def _page_overview(summary) -> None:
    st.header("Overview")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")

    spec = store.load_spec(name)

    # P3 (Chris, 2026-12-17): setup summary cards + hero insight cards
    _render_setup_cards(spec)
    runs = store.effective_runs(name)
    if runs:
        rows = []
        for r in runs:
            row: dict[str, object] = {}
            row.update(r.values)
            row.update(r.responses)
            rows.append(row)
        _render_hero_cards(spec, pd.DataFrame(rows))
    else:
        st.caption("No data yet — seed or ingest runs to light up the hero insight cards.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completed runs", summary.n_runs)
    c2.metric("Failed runs", summary.n_failed)
    c3.metric("Pending runs", summary.n_pending)
    c4.metric("Iterations", summary.n_iterations)
    st.caption(
        f"{summary.n_runs} completed · {summary.n_failed} failed · "
        f"{summary.n_pending} pending · {summary.n_iterations} iterations"
    )

    st.subheader("Predictors")
    pred_rows = []
    for p in spec.predictors:
        if isinstance(p, CategoricalSpec):
            pred_rows.append({"name": p.name, "kind": "categorical", "levels": ", ".join(p.levels)})
        else:
            pred_rows.append(
                {"name": p.name, "kind": "continuous", "min": p.min, "max": p.max, "units": p.units}
            )
    st.dataframe(pd.DataFrame(pred_rows))
    st.subheader("Responses")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "name": r.name,
                    "direction": r.direction,
                    "role": r.role,
                    "weight": r.weight,
                    "formula": r.formula or "",
                }
                for r in spec.responses
            ]
        )
    )
    st.caption(_sparsity_posture(spec))

    # Chris 2026-12-17: constraint profiles must be legible here once uploaded
    # and remembered for the study (same source of truth as the Request page).
    saved_constraints = store.load_constraints(name)
    st.subheader("Constraints")
    if saved_constraints:
        st.caption(_constraints_caption(saved_constraints))
        with st.expander("View profile JSON"):
            st.code(saved_constraints, language="json")
    else:
        st.caption("No constraint profile saved — upload one on Request candidates.")

    iters = store.iterations(name)
    st.subheader("Convergence")
    if not iters:
        st.caption("No iterations yet — request a candidate batch to start the loop.")
        return
    rep = convergence_report(iters)
    st.markdown(
        f"stable: **{rep.stable}** · streak: {rep.stable_for} · iterations: {rep.n_iterations}"
    )
    if rep.best_observed:
        st.dataframe(
            pd.DataFrame(
                [{"response": k, "best_observed": v} for k, v in rep.best_observed.items()]
            )
        )
    traj = pd.DataFrame([rec.get("best_observed", {}) for rec in iters])
    if not traj.empty:
        st.line_chart(traj)


def _cell_css(cell) -> str:
    """Sign-based background CSS for a display cell string (e.g. '+0.72**')."""
    s = str(cell).rstrip("*").strip()
    if not s:
        return ""
    try:
        return corr_cell_css(float(s))
    except ValueError:
        return ""


_CLUSTER_PALETTE = (
    "background-color: rgba(255, 127, 14, 0.6)",  # orange
    "background-color: rgba(44, 160, 44, 0.6)",  # green
    "background-color: rgba(148, 103, 189, 0.6)",  # purple
    "background-color: rgba(140, 86, 75, 0.6)",  # brown
    "background-color: rgba(227, 119, 194, 0.6)",  # pink
    "background-color: rgba(188, 189, 34, 0.6)",  # olive
    "background-color: rgba(23, 190, 207, 0.6)",  # cyan
)


def _corr_styler(table: pd.DataFrame):
    """Cell-string correlation table -> pandas Styler with sign-based backgrounds."""
    return table.style.map(_cell_css)


def _cluster_styler(table: pd.DataFrame, labels: dict[str, int]):
    """Sign-colored correlation table with cluster identity on the diagonal.

    Chris, 2026-12-16: a gray wash over cross-cluster cells buried the sign
    coloring (most cells of a wide table are cross-cluster). Instead every
    cell keeps its sign color, and each predictor's diagonal cell carries a
    categorical cluster color — streamlit's dataframe canvas renders cell
    backgrounds but ignores header/border CSS, so the diagonal is the
    identity axis.
    """
    def _row(row: pd.Series) -> pd.Series:
        row_cluster = labels.get(row.name)
        out = pd.Series("", index=row.index)
        for col in row.index:
            if col == row.name and row_cluster is not None:
                out[col] = _CLUSTER_PALETTE[(row_cluster - 1) % len(_CLUSTER_PALETTE)]
            else:
                out[col] = _cell_css(row[col])
        return out
    return table.style.apply(_row, axis=1)


def _leaderboard_styler(lb: pd.DataFrame, n_responses: int):
    """Interaction leaderboard with coherence cells banded by noise band.

    green = k ≥ 5 (mechanism candidate), yellow = k = 4 (noise ceiling),
    red = k ≤ 3 (chance-level), where k = round(coherence × n_responses)
    (Chris, 2026-12-16).
    """
    def _row(row: pd.Series) -> pd.Series:
        out = pd.Series("", index=row.index)
        out["coherence"] = coherence_cell_css(float(row["coherence"]), n_responses)
        return out
    return lb.style.apply(_row, axis=1)


def _page_correlations(summary) -> None:
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    runs = store.effective_runs(summary.name)
    if not runs:
        st.caption("No runs yet.")
        return
    spec = store.load_spec(summary.name)
    rows = []
    for r in runs:
        row: dict[str, object] = {}
        row.update(r.values)
        row.update(r.responses)
        rows.append(row)
    frame = pd.DataFrame(rows)

    st.subheader("Predictor covariance")
    cluster = st.checkbox(
        "Hierarchical clustering",
        key="corr-cluster",
        help="Reorder rows/columns to group correlated predictors together (average linkage on 1−|r|).",
    )
    cov = predictor_covariance_table(spec, frame, cluster=cluster)
    if cov.empty:
        st.caption("No correlatable predictors (continuous or ordinal) yet.")
    elif cluster:
        st.dataframe(_cluster_styler(cov, cluster_labels(spec, frame)), width="stretch")
    else:
        st.dataframe(_corr_styler(cov), width="stretch")
    st.caption(
        "cells = Pearson r with significance stars (*** p<0.001 · ** p<0.01 · * p<0.05) · "
        "blue = positive, red = negative · unordered categoricals are excluded; "
        "ordinal levels encode 0..k−1"
        + (" · clustering reorders rows/columns into correlated blocks; "
           "each predictor's diagonal cell carries its cluster color"
           if cluster else "")
    )

    st.subheader("Response ↔ response")
    rr = response_response_table(spec, frame)
    if rr.empty:
        st.caption("No responses yet.")
    else:
        st.dataframe(_corr_styler(rr), width="stretch")

    st.subheader("Predictor ↔ response")
    pr = predictor_response_table(spec, frame)
    if pr.empty:
        st.caption("No correlatable predictors (continuous or ordinal) yet.")
    else:
        st.dataframe(_corr_styler(pr), width="stretch")
    st.caption(
        "continuous/ordinal rows = Spearman ρ with t-test stars; "
        "unordered categorical rows = correlation ratio η with one-way ANOVA F-test stars"
    )

    st.subheader("Influence on responses")
    # width="content" (2026-12-17 feedback): stretched nested compositions
    # overflow the main area horizontally; the bounded _CHART_WIDTH decides.
    st.altair_chart(influence_facet_chart(spec, frame), width="content")

    st.subheader("Interaction pairs")
    resp_names = list(spec.response_names)
    if resp_names:
        sel_resp = st.selectbox(
            "Response",
            resp_names,
            key="corr-interaction-response",
            help="Pick a response to rank predictor pairs by the ΔR² their product term adds over a main-effects model.",
        )
        pairs = interaction_pairs(spec, frame, sel_resp, k=12)
        coh = interaction_coherence(spec, frame, k=12)
    else:
        pairs, coh = [], CoherenceMap()
    if pairs:
        lb = pd.DataFrame(
            [
                {
                    "pair": f"{p.pair[0]} × {p.pair[1]}",
                    "ΔR²": p.dr2,
                    "coherence": coh.get(p.pair, 0.0),
                }
                for p in pairs
            ]
        )
        st.dataframe(_leaderboard_styler(lb, coh.n_responses), width="stretch")
    else:
        st.caption("No interaction signal yet — need at least two correlatable predictors with runs.")
    st.caption(
        "ΔR² = extra response variance explained by the xᵢ·xⱼ product term over a main-effects model · "
        f"coherence = fraction of the {coh.n_responses} informative responses whose top-12 leaderboard "
        "contains the pair · noise bands (k = coherence × informative responses): "
        "green k ≥ 5 = mechanism candidate · yellow k = 4 = noise ceiling · "
        "red k ≤ 3 = chance-level · unordered categoricals are excluded from product terms"
    )


def _page_response_profiles(summary) -> None:
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    profiles = all_candidate_profiles(store.iterations(summary.name))
    if not profiles:
        st.caption("No candidates yet — request a batch on the **Request candidates** page.")
        return
    training = training_by_response(store.training_runs(summary.name))
    spec = store.load_spec(summary.name)
    gens = sorted({p.generation for p in profiles})
    kinds = sorted({p.kind for p in profiles})
    # Chris 2026-12-17: the three select filters share one horizontal row
    # instead of stacking; the input-columns toggle moves down to sit directly
    # above the table it controls.
    col_gen, col_kind, col_candidate = st.columns(3)
    with col_gen:
        gen_filter = st.multiselect(
            "Generations", gens, default=gens, key="resp-profile-gen-filter",
            help="Which optimization generations to include. A generation is one requested "
                 "candidate batch (its iteration number); 0 = legacy records without one.",
        )
    with col_kind:
        kind_filter = st.multiselect(
            "Candidate kinds", kinds, default=kinds, key="resp-profile-kind-filter",
            help="optimal = acquisition-driven candidates; exploratory = uncertainty-driven candidates.",
        )
    shown = [p for p in profiles if p.generation in gen_filter and p.kind in kind_filter]
    if not shown:
        st.caption("No candidates match the current generation/kind filters.")
        return
    ids = [p.run_id for p in shown]
    with col_candidate:
        selected = st.selectbox(
            "Candidate", ids, key="resp-profile-candidate",
            help="Which candidate the chart below focuses on. "
                 "The comparison table always shows every candidate matching the filters.",
        )
    show_inputs = st.checkbox(
        "Show input (predictor) columns", value=True, key="resp-profile-show-inputs",
        help="Adds one column per predictor holding the candidate's input value, so "
             "candidates can be compared side by side. Uncheck for a compact view.",
    )
    st.subheader(f"Candidates — all generations ({len(shown)} of {len(profiles)})")
    st.dataframe(profile_summary_frame(shown, spec, include_inputs=show_inputs),
                  width="stretch", hide_index=True)
    sel = next(p for p in shown if p.run_id == selected)
    # Chris 2026-12-17: 3+ responses split into two side-by-side columns
    # (first half left, second half right; odd counts give the left the extra)
    # to halve the vertical scrolling. Each column chart is responsive
    # (width=None + stretch): its total SVG width fits its column, so the two
    # side by side sum to the same width as the stretch dataframe above.
    resp_specs = spec.responses
    if len(resp_specs) >= 3:
        half = (len(resp_specs) + 1) // 2
        col_left, col_right = st.columns(2)
        with col_left:
            st.altair_chart(
                response_profile_chart(
                    spec, sel, training,
                    responses=resp_specs[:half], width=None,
                ),
                width="stretch",
            )
        with col_right:
            st.altair_chart(
                response_profile_chart(
                    spec, sel, training,
                    responses=resp_specs[half:], width=None,
                ),
                width="stretch",
            )
    else:
        # width="content": stretched nested compositions overflow the main
        # area horizontally; the bounded chart width decides.
        st.altair_chart(response_profile_chart(spec, sel, training), width="content")
    st.caption(
        "one panel per response, each on its own scale · faint box: training values · "
        "red point: predicted mean · red bar: 95% CI · green band: target range · "
        "hover a point for mean / std / train n"
    )


def _page_pareto(summary) -> None:
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    spec = store.load_spec(summary.name)
    objs = [r for r in spec.responses if r.role == "optimize"]
    if len(objs) < 2:
        st.caption(
            f"Pareto view needs 2+ optimize-role responses — this study has {len(objs)}."
        )
        return
    names = [r.name for r in objs]
    observed = []
    for run in store.effective_runs(summary.name):
        vals = []
        ok = True
        for n in names:
            v = run.responses.get(n)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                ok = False
                break
            vals.append(float(v))
        if ok:
            observed.append(tuple(vals))
    candidates = []
    for p in candidate_profiles(store.iterations(summary.name)):
        vals = []
        ok = True
        for n in names:
            ms = p.predicted.get(n)
            if ms is None:
                ok = False
                break
            vals.append(float(ms[0]))
        if ok:
            candidates.append(tuple(vals))
    if not observed and not candidates:
        st.caption("No data yet — seed data or request a batch.")
        return
    fig = pareto_figure(spec, observed, candidates)
    st.pyplot(fig)
    st.caption(
        "gold ring = Pareto front member (dominance over the optimize-role responses) · "
        "blue ● = observed runs · red ★ = latest-batch candidates · "
        "target responses participate via |value − target|"
    )


def _page_sensitivity(summary) -> None:
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    spec = store.load_spec(summary.name)
    runs = store.effective_runs(summary.name)
    if not runs:
        st.caption("No runs yet.")
        return
    rows: list[dict[str, object]] = []
    for r in runs:
        row: dict[str, object] = {}
        row.update(r.values)
        row.update(r.responses)
        rows.append(row)
    frame = pd.DataFrame(rows)
    resp_names = list(spec.response_names)
    resp = st.selectbox(
        "Response",
        resp_names,
        key="sens-response",
        help=(
            "Which response to analyze. All responses are listed regardless of role — "
            "the view is read-only statistics over observed runs."
        ),
    )
    deps = input_dependence(spec, frame, resp)
    if not deps:
        st.caption(f"No dependence information available for {resp!r}.")
        return
    st.pyplot(sensitivity_figure(spec, frame, resp))
    st.caption(
        "ρ = Spearman rank correlation (continuous & ordinal inputs) · "
        "η = correlation ratio (nominal inputs) · sorted by |dependence|"
    )
    cont = [p.name for p in spec.predictors if not isinstance(p, CategoricalSpec)]
    if len(cont) < 2:
        st.caption(
            f"Interaction surface needs 2+ continuous inputs — this study has {len(cont)}."
        )
        return
    x_name = st.selectbox(
        "Interaction X",
        cont,
        key="sens-x",
        help="Left axis of the interaction surface. Pick freely — the default is just the first continuous input.",
    )
    y_name = st.selectbox(
        "Interaction Y",
        [c for c in cont if c != x_name],
        key="sens-y",
        help="Right axis of the interaction surface. Any continuous input other than X.",
    )
    st.pyplot(interaction_figure(spec, frame, resp, x_name, y_name))
    st.caption(
        "GP surrogate mean fit to observed runs; other inputs fixed at median/mode. "
        "For optimize-role responses the observed cloud is optimizer-shaped."
    )


def _page_data(summary) -> None:
    st.header("Data")
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    runs = store.effective_runs(summary.name)
    if not runs:
        st.caption("No runs yet.")
        return
    rows = []
    for r in runs:
        row: dict[str, object] = {"run_id": r.run_id, "status": r.status}
        row.update(r.values)
        row.update(r.responses)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows))


def _page_iterations(summary) -> None:
    st.header("Iterations")
    if summary is None:
        _no_studies()
        return
    if summary.archived:
        st.warning(f"Study {summary.name!r} is archived — read-only.")
    iters = store.iterations(summary.name)
    if not iters:
        st.caption("No iterations yet — request a candidate batch to start the loop.")
        return
    rows: list[dict[str, object]] = []
    for rec in iters:
        row: dict[str, object] = {
            "iteration": rec.get("iteration"),
            "timestamp": rec.get("timestamp"),
            "model": rec.get("model"),
            "seed": rec.get("seed"),
            "n_runs": rec.get("n_runs"),
        }
        for k, v in (rec.get("cv_r2") or {}).items():
            row[f"cv_r2::{k}"] = v
        rows.append(row)
    st.dataframe(pd.DataFrame(rows))
    cv_traj = pd.DataFrame(
        [{"iteration": rec.get("iteration"), **(rec.get("cv_r2") or {})} for rec in iters]
    )
    if len(cv_traj.columns) > 1:
        st.caption("CV R² per response across iterations — model performance over time.")
        st.line_chart(cv_traj.set_index("iteration"))
    else:
        st.caption("No CV R² recorded for these iterations yet.")


def _page_request(summary) -> None:
    st.header("Request candidates")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")
        return
    spec = store.load_spec(name)
    no_data = summary.n_runs == 0
    if no_data:
        st.info("No completed runs yet — ingest results first.")
    disabled = no_data

    # Option B layout (Chris, 2026-12-17): four bordered cards in a 2x2 grid —
    # every control stays visible. No st.form: form batching freezes dependent
    # widget state until submit, which would strand the sparsity budget input
    # disabled while its enabling checkbox sits outside the form. Generation
    # still happens only on the submit click below.
    row1 = st.columns(2)
    with row1[0], st.container(border=True):
        st.markdown("**Batch shape**")
        n = st.number_input(
            "Optimal candidates (n)",
            min_value=1,
            max_value=200,
            value=3,
            key="req-n",
            disabled=disabled,
            help="How many optimal (acquisition-driven) candidates to generate this round.",
        )
        seed = st.number_input(
            "Seed",
            min_value=0,
            value=0,
            step=1,
            key="req-seed",
            disabled=disabled,
            help="RNG seed for reproducible candidate generation. Same seed + same data = same batch.",
        )
        n_explore = st.number_input(
            "Exploratory candidates",
            min_value=0,
            max_value=200,
            value=0,
            key="req-n-explore",
            disabled=disabled,
            help="Extra uncertainty-driven (exploratory) candidates appended after the optimal batch.",
        )
        st.caption(_sparsity_posture(spec))
    with row1[1], st.container(border=True):
        st.markdown("**Model & target**")
        model = st.selectbox(
            "Surrogate model",
            MODELS,
            key="req-model",
            disabled=disabled,
            help=HELP_MODEL,
        )
        target_opts = ["(auto)"] + [r.name for r in spec.responses if r.role == "optimize"]
        target = st.selectbox(
            "Target response",
            target_opts,
            key="req-target",
            disabled=disabled,
            help=HELP_TARGET,
        )
        explore_choice = st.selectbox(
            "Exploratory sparsity",
            ["(inherit from study)", "Follow budget", "Dense explore"],
            key="req-sparsity-explore",
            disabled=disabled,
            help="(inherit) uses the study's sparsity_explore setting. Follow budget: "
            "exploratory picks honor the sparsity budget. Dense explore: exploratory picks "
            "ignore the budget (cardinality groups are still enforced).",
        )
        formula_names = [r.name for r in spec.responses if r.formula is not None]
        if formula_names:
            st.caption(
                f"Formula responses (computed exactly, zero uncertainty): "
                f"{', '.join(formula_names)}"
            )
    row2 = st.columns(2)
    with row2[0], st.container(border=True):
        st.markdown("**Constraints**")
        # P4: persistent constraint profile — sticks until changed or cleared.
        # The uploader is handled first so a fresh upload renders its status caption
        # and clear button in the SAME run (no one-run lag).
        uploaded = st.file_uploader(
            "Upload constraint profile JSON",
            type=["json"],
            key="req-constraints-upload",
            help="Saved to the study — sticks until changed or cleared.",
        )
        if uploaded is not None:
            text = uploaded.getvalue().decode("utf-8")
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                st.error(f"Constraint profile JSON is invalid: {exc}")
            else:
                store.save_constraints(name, text)
                st.session_state["req-constraints"] = text
                st.toast("Constraint profile saved — applied to subsequent requests.")
        saved_constraints = store.load_constraints(name)
        if saved_constraints and st.button("Clear saved profile", key="req-clear-constraints"):
            store.clear_constraints(name)
            st.session_state["req-constraints"] = ""
            st.toast("Constraint profile cleared.")
            saved_constraints = None
        if saved_constraints:
            st.caption(_constraints_caption(saved_constraints))
        constraints = st.text_area(
            "Constraint profile JSON (optional)",
            value=saved_constraints or "",
            key="req-constraints",
            height=96,
            disabled=disabled,
            help=HELP_CONSTRAINTS,
        )
        rounding = st.text_area(
            "Rounding increments JSON (optional)",
            value="",
            key="req-rounding",
            height=96,
            disabled=disabled,
            help=HELP_ROUNDING,
        )
    with row2[1], st.container(border=True):
        st.markdown("**Advanced**")
        sparsity_override = st.checkbox(
            "Override sparsity budget for this batch",
            value=False,
            key="req-sparsity-override",
            disabled=disabled,
            help="Limit active predictors per proposed point in this batch only — the study "
            "spec is unchanged.",
        )
        sparsity_budget_override = st.number_input(
            "Sparsity budget (override)",
            min_value=1,
            value=1,
            key="req-sparsity-budget",
            disabled=disabled or not sparsity_override,
            help="At most N active predictors per proposed point in this batch.",
        )
        weights = st.text_input(
            "Weight overrides (name=value,name=value)",
            value="",
            key="req-weights",
            disabled=disabled,
            help=HELP_WEIGHTS,
        )
        no_warm = st.checkbox(
            "Cold start (ignore warm-start theta)",
            value=False,
            key="req-no-warm-start",
            disabled=disabled,
            help="Force a cold start: ignore the GP hyperparameters (theta) recorded in the last iteration's audit trail.",
        )
        st.caption("Batch-only overrides — the study spec is unchanged.")

    if st.button(
        "Generate batch",
        key="req-generate",
        type="primary",
        disabled=disabled,
        width="stretch",
    ):
        _generate(
            name, n, seed, n_explore, model, target, weights, constraints, rounding, no_warm,
            sparsity_budget=int(sparsity_budget_override) if sparsity_override else None,
            sparsity_explore={"(inherit from study)": None, "Follow budget": True, "Dense explore": False}[explore_choice],
        )

    batch = st.session_state.get("batch")
    if batch and batch["name"] == name:
        st.subheader(f"Iteration {batch['iteration']}: {len(batch['df'])} candidates")
        st.dataframe(batch["df"])
        st.download_button(
            "Download candidates CSV",
            data=batch["csv"],
            file_name=batch["filename"],
            mime="text/csv",
            key="req-download",
        )


def _constraints_caption(text: str) -> str:
    """One-line status for a study's persisted constraint profile (P4)."""
    pname = None
    try:
        cd = json.loads(text)
        if isinstance(cd, dict):
            pname = cd.get("name")
    except json.JSONDecodeError:
        pass
    return f"Saved constraint profile: **{pname or '(unnamed)'}** — sticks until changed or cleared."


def _sparsity_posture(spec) -> str:
    """One-line human-readable summary of a study's sparsity settings."""
    budget = spec.sparsity_budget if spec.sparsity_budget is not None else "none"
    explore = "follows the budget" if spec.sparsity_explore else "dense"
    groups = ", ".join(g.name for g in spec.cardinality_groups) or "none"
    return f"Study sparsity: budget {budget} · exploratory picks: {explore} · groups: {groups}"


def _generate(
    name, n, seed, n_explore, model, target, weights, constraints, rounding, no_warm,
    sparsity_budget=None, sparsity_explore=None,
) -> None:
    """Run the CLI's study optimize path and surface its results in the UI."""
    fd, out_path = tempfile.mkstemp(prefix="formulab_batch_", suffix=".csv")
    os.close(fd)
    args = argparse.Namespace(
        study=name,
        weights=weights or None,
        seed=int(seed),
        n=int(n),
        n_explore=int(n_explore),
        target=None if target == "(auto)" else target,
        model=model,
        constraints=constraints or None,
        rounding=rounding or None,
        sparsity_budget=sparsity_budget,
        sparsity_explore=sparsity_explore,
        no_warm_start=no_warm,
        out=out_path,
    )
    err: Exception | None = None
    try:
        with st.status("Generating batch — fitting surrogate…", expanded=True) as status:
            try:
                _cmd_optimize_study(args)
                df = pd.read_csv(out_path, dtype={"run_id": str})
                with open(out_path, "rb") as f:
                    csv_bytes = f.read()
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                err = exc
                status.update(label=f"Could not generate candidates: {exc}", state="error")
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass
    if err is not None:
        return
    status.update(label=f"Batch ready — {len(df)} candidates", state="complete")
    st.toast(f"Batch ready — {len(df)} candidates.")

    iteration = len(store.iterations(name))
    st.session_state["batch"] = {
        "name": name,
        "df": df,
        "iteration": iteration,
        "csv": csv_bytes,
        "filename": f"{name}_iteration_{iteration:03d}.csv",
    }
    st.session_state["flash"] = (
        f"Iteration {iteration}: {len(df)} candidates generated for study {name!r}"
    )
    st.rerun()


def _page_seed(summary) -> None:
    st.header("Seed data")
    st.caption("Load an initial dataset into the selected study — one row per historical run.")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")
        return

    uploaded = st.file_uploader(
        "Seed CSV file",
        type=["csv"],
        key="seed-file",
        help=HELP_SEED_CSV,
    )
    text = st.text_area(
        "…or paste CSV",
        key="seed-csv",
        height=200,
        help=HELP_SEED_CSV,
    )
    if st.button("Seed study", key="seed-submit", type="primary"):
        if uploaded is not None:
            content = uploaded.getvalue()
        else:
            content = (text or "").encode("utf-8")
        if not content.strip():
            st.error("Nothing to seed: paste CSV or upload a file.")
            return
        fd, path = tempfile.mkstemp(prefix="formulab_seed_", suffix=".csv")
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        try:
            s = store.seed_csv(name, path)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Seed failed: {exc}")
            return
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        st.session_state["flash"] = (
            f"Seeded {s.n_appended} run(s) into {name!r}: "
            f"{s.n_superseded} superseded, {s.n_failed} failed"
        )
        st.rerun()


def _page_ingest(summary) -> None:
    st.header("Ingest results")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")
        return

    uploaded = st.file_uploader(
        "Results CSV",
        type=["csv"],
        key="ingest-file",
        help=HELP_INGEST_CSV,
    )
    text = st.text_area(
        "…or paste CSV (must include a run_id column)",
        key="ingest-csv",
        height=200,
        help=HELP_INGEST_CSV,
    )
    if st.button("Ingest", key="ingest-submit", type="primary"):
        if uploaded is not None:
            content = uploaded.getvalue()
        else:
            content = (text or "").encode("utf-8")
        if not content.strip():
            st.error("Nothing to ingest: paste CSV or upload a file.")
            return
        fd, path = tempfile.mkstemp(prefix="formulab_ingest_", suffix=".csv")
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        try:
            s = store.ingest_csv(name, path)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Ingest failed: {exc}")
            return
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        st.session_state["flash"] = (
            f"Ingested {s.n_appended} run(s) into {name!r}: "
            f"{s.n_superseded} superseded, {s.n_failed} failed"
        )
        st.rerun()


if __name__ == "__main__":
    main()
