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
import os
import tempfile

import pandas as pd
import streamlit as st

from formulab import store
from formulab.cli import _cmd_optimize_study
from formulab.convergence import convergence_report
from formulab.spec import CategoricalSpec, spec_from_dict

PAGES = ["Overview", "New study", "Data", "Request candidates", "Ingest results"]
MODELS = ["gp", "ensemble", "ensemble+rf"]


def main() -> None:
    st.set_page_config(page_title="FormuLab", layout="wide")

    # Flash messages survive the st.rerun() that follows a store mutation.
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    st.sidebar.title("FormuLab")
    page = st.sidebar.radio("Page", PAGES, key="nav-page")

    studies = store.list_studies()
    selected = None
    if studies:
        names = [s.name for s in studies]
        chosen = st.sidebar.selectbox("Study", names, key="study-select")
        selected = next(s for s in studies if s.name == chosen)
        if selected.archived:
            st.sidebar.warning(f"Study {selected.name!r} is archived — read-only.")
        elif st.sidebar.button("Archive study", key="archive-study"):
            store.archive_study(selected.name)
            st.session_state["flash"] = f"Archived study {selected.name!r}"
            st.rerun()

    if page == "New study":
        _page_new_study()
    elif page == "Overview":
        _page_overview(selected)
    elif page == "Data":
        _page_data(selected)
    elif page == "Request candidates":
        _page_request(selected)
    elif page == "Ingest results":
        _page_ingest(selected)


def _no_studies() -> None:
    st.info("No studies yet — create one on the **New study** page.")


# --------------------------------------------------------------------------- #
# pages
# --------------------------------------------------------------------------- #


def _page_new_study() -> None:
    st.header("New study")
    name = st.text_input("Study name", key="new-study-name")
    uploaded = st.file_uploader("Spec JSON file", type=["json"], key="new-study-spec-file")
    spec_text = st.text_area("Spec JSON", key="new-study-spec", height=240)
    if uploaded is not None:
        spec_text = uploaded.getvalue().decode("utf-8")

    if st.button("Create study", key="create-study", type="primary"):
        if not name.strip():
            st.error("Study name is required.")
            return
        try:
            spec = spec_from_dict(json.loads(spec_text))
            path = store.create_study(name.strip(), spec)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Could not create study: {exc}")
            return
        st.session_state["flash"] = f"Created study {name.strip()!r} at {path}"
        st.rerun()


def _page_overview(summary) -> None:
    st.header("Overview")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completed runs", summary.n_runs)
    c2.metric("Failed runs", summary.n_failed)
    c3.metric("Pending runs", summary.n_pending)
    c4.metric("Iterations", summary.n_iterations)
    st.caption(
        f"{summary.n_runs} completed · {summary.n_failed} failed · "
        f"{summary.n_pending} pending · {summary.n_iterations} iterations"
    )

    spec = store.load_spec(name)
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
                {"name": r.name, "direction": r.direction, "role": r.role, "weight": r.weight}
                for r in spec.responses
            ]
        )
    )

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

    n = st.number_input(
        "Optimal candidates (n)",
        min_value=1,
        max_value=200,
        value=3,
        key="req-n",
        disabled=disabled,
    )
    seed = st.number_input("Seed", min_value=0, value=0, step=1, key="req-seed", disabled=disabled)
    n_explore = st.number_input(
        "Exploratory candidates",
        min_value=0,
        max_value=200,
        value=0,
        key="req-n-explore",
        disabled=disabled,
    )
    model = st.selectbox("Surrogate model", MODELS, key="req-model", disabled=disabled)
    target_opts = ["(auto)"] + [r.name for r in spec.responses if r.role == "optimize"]
    target = st.selectbox("Target response", target_opts, key="req-target", disabled=disabled)
    weights = st.text_input(
        "Weight overrides (name=value,name=value)", value="", key="req-weights", disabled=disabled
    )
    constraints = st.text_area(
        "Constraint profile JSON (optional)",
        value="",
        key="req-constraints",
        height=96,
        disabled=disabled,
    )
    rounding = st.text_area(
        "Rounding increments JSON (optional)",
        value="",
        key="req-rounding",
        height=96,
        disabled=disabled,
    )
    no_warm = st.checkbox(
        "Cold start (ignore warm-start theta)",
        value=False,
        key="req-no-warm-start",
        disabled=disabled,
    )

    if st.button("Generate batch", key="req-generate", type="primary", disabled=disabled):
        _generate(name, n, seed, n_explore, model, target, weights, constraints, rounding, no_warm)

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


def _generate(
    name, n, seed, n_explore, model, target, weights, constraints, rounding, no_warm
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
        no_warm_start=no_warm,
        out=out_path,
    )
    try:
        _cmd_optimize_study(args)
        df = pd.read_csv(out_path, dtype={"run_id": str})
        with open(out_path, "rb") as f:
            csv_bytes = f.read()
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        st.error(f"Could not generate candidates: {exc}")
        return
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass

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


def _page_ingest(summary) -> None:
    st.header("Ingest results")
    if summary is None:
        _no_studies()
        return
    name = summary.name
    if summary.archived:
        st.warning(f"Study {name!r} is archived — read-only.")
        return

    uploaded = st.file_uploader("Results CSV", type=["csv"], key="ingest-file")
    text = st.text_area(
        "…or paste CSV (must include a run_id column)", key="ingest-csv", height=200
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
