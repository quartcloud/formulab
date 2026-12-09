"""Cycle 2: FormulaModel (exact surrogate) + formula enrichment at ingestion.

The formula is the source of truth for formula responses: every run that
enters the system gets its formula response values computed from its
predictor values, overwriting anything the caller supplied.  Pending runs
are system-generated proposals (not observations) and pass through
enrichment unchanged.
"""

import numpy as np
import pytest

from formulab import store
from formulab.dataset import Dataset, Run
from formulab.model import FormulaModel
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _formula_spec():
    return StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x1", min=0.0, max=10.0),),
        responses=(ResponseSpec(name="y", formula="2*x1 + 3"),),
    )


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))


# --------------------------------------------------------------------------- #
# FormulaModel: exact surrogate, duck-typed contract
# --------------------------------------------------------------------------- #


def test_formula_model_predict_exact():
    fm = FormulaModel("y", np.array([[1.0], [2.0], [3.0]]), "2*x1 + 3", ["x1"])
    mean, std = fm.predict(np.array([[1.0], [2.0], [3.0]]))
    assert np.allclose(mean, [5.0, 7.0, 9.0])
    assert np.all(std == 0.0)


def test_formula_model_y_is_formula_on_training_rows():
    fm = FormulaModel("y", np.array([[0.0], [5.0], [10.0]]), "2*x1 + 3", ["x1"])
    assert np.allclose(fm.y, [3.0, 13.0, 23.0])


def test_formula_model_member_stds_zeros():
    fm = FormulaModel("y", np.zeros((3, 1)), "2*x1 + 3", ["x1"])
    stds = fm.member_stds(np.array([[1.0], [2.0]]))
    assert stds.shape == (1, 2)
    assert np.all(stds == 0.0)


def test_formula_model_cv_report_exact():
    fm = FormulaModel("y", np.zeros((5, 1)), "2*x1 + 3", ["x1"])
    report = fm.cv_report()
    assert report["r2"] == 1.0
    assert report["n_folds"] == 0  # exact by construction; no folds needed


def test_formula_model_family():
    fm = FormulaModel("y", np.zeros((3, 1)), "2*x1", ["x1"])
    assert fm.family == "formula"


def test_formula_model_predict_1d_input():
    fm = FormulaModel("y", np.zeros((1, 1)), "2*x1 + 3", ["x1"])
    mean, std = fm.predict(np.array([4.0]))
    assert np.allclose(np.asarray(mean).reshape(-1), [11.0])
    assert np.all(np.asarray(std).reshape(-1) == 0.0)


def test_formula_model_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown name"):
        FormulaModel("y", np.zeros((3, 1)), "2*x9 + 3", ["x1"])


def test_formula_model_binds_columns_by_name():
    # Column order of X is given by predictor_names; the formula binds by name,
    # so its variable order need not match the column order.
    names = ["x1", "x2"]
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    fm = FormulaModel("y", X, "x2 * 10 + x1", names)
    mean, _ = fm.predict(X)
    assert np.allclose(mean, [21.0, 43.0])  # row2: 4*10 + 3


# --------------------------------------------------------------------------- #
# enrichment at Dataset.add_run
# --------------------------------------------------------------------------- #


def test_add_run_enrichment_overwrites_user_formula_values():
    ds = Dataset(_formula_spec())
    ds.add_run(Run(run_id="r1", values={"x1": 1.0}, responses={"y": 999.0}))
    assert ds.runs[0].responses["y"] == 5.0  # 2*1 + 3, not the user's 999


def test_add_run_enrichment_fills_missing_formula_responses():
    # A completed run whose only response is a formula response validates:
    # enrichment happens before the completed-requires-response-data check.
    ds = Dataset(_formula_spec())
    ds.add_run(Run(run_id="r1", values={"x1": 2.0}, responses={}))
    assert ds.runs[0].responses["y"] == 7.0


def test_add_run_enrichment_preserves_non_formula_responses():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x1", min=0.0, max=10.0),),
        responses=(
            ResponseSpec(name="y_formula", formula="2*x1"),
            ResponseSpec(name="y_obs"),
        ),
    )
    ds = Dataset(spec)
    ds.add_run(
        Run(run_id="r1", values={"x1": 3.0}, responses={"y_formula": 0.0, "y_obs": 42.0})
    )
    r = ds.runs[0]
    assert r.responses["y_formula"] == 6.0
    assert r.responses["y_obs"] == 42.0  # untouched


def test_add_run_enrichment_multiple_formula_responses():
    spec = StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="x1", min=0.0, max=10.0),
            PredictorSpec(name="x2", min=0.0, max=10.0),
        ),
        responses=(
            ResponseSpec(name="cost", formula="x1 + x2"),
            ResponseSpec(name="profit", formula="10*x1 - x2"),
        ),
    )
    ds = Dataset(spec)
    ds.add_run(Run(run_id="r1", values={"x1": 2.0, "x2": 3.0}, responses={}))
    r = ds.runs[0]
    assert r.responses["cost"] == 5.0
    assert r.responses["profit"] == 17.0


def test_add_run_enrichment_skips_pending_runs():
    # Pending runs are system-generated proposals, not observations: they keep
    # empty responses so n_pending counts and training_runs semantics hold.
    ds = Dataset(_formula_spec())
    ds.add_run(Run(run_id="p1", values={"x1": 5.0}, responses={}, status="pending"))
    assert ds.runs[0].responses == {}


def test_add_run_enrichment_failed_runs_get_formula_values():
    # Failed runs are observations with failed outcomes; their formula response
    # is still exact (training_runs excludes them by status, not by data).
    ds = Dataset(_formula_spec())
    ds.add_run(Run(run_id="f1", values={"x1": 5.0}, responses={"y": None}, status="failed"))
    assert ds.runs[0].responses["y"] == 13.0


def test_add_run_without_formula_responses_is_unchanged():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x1", min=0.0, max=10.0),),
        responses=(ResponseSpec(name="y"),),
    )
    ds = Dataset(spec)
    run = Run(run_id="r1", values={"x1": 1.0}, responses={"y": 42.0})
    ds.add_run(run)
    assert ds.runs[0] == run


# --------------------------------------------------------------------------- #
# enrichment at the store write paths
# --------------------------------------------------------------------------- #


def test_append_runs_enriches_formula_values():
    store.create_study("s", _formula_spec())
    store.append_runs("s", [Run(run_id="r1", values={"x1": 1.0}, responses={"y": 999.0})])
    eff = store.effective_runs("s")
    assert eff[0].responses["y"] == 5.0


def test_ingest_csv_formula_only_rows_mark_completed(tmp_path):
    # A formula-only study ingesting predictor-only CSV rows: the formula
    # response is computable, so rows are completed (not failed) and exact.
    store.create_study("s", _formula_spec())
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,x1\nr1,1.0\nr2,2.0\n")
    summary = store.ingest_csv("s", csv)
    assert summary.n_failed == 0
    eff = store.effective_runs("s")
    assert [r.responses["y"] for r in eff] == [5.0, 7.0]
    assert all(r.status == "completed" for r in eff)


def test_ingest_csv_overwrites_wrong_formula_column(tmp_path):
    store.create_study("s", _formula_spec())
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,x1,y\nr1,1.0,999.0\n")
    store.ingest_csv("s", csv)
    eff = store.effective_runs("s")
    assert eff[0].responses["y"] == 5.0


def test_seed_csv_enriches_formula_values(tmp_path):
    store.create_study("s", _formula_spec())
    csv = tmp_path / "seed.csv"
    csv.write_text("x1\n1.0\n2.0\n")
    store.seed_csv("s", csv)
    eff = store.effective_runs("s")
    assert [r.responses["y"] for r in eff] == [5.0, 7.0]
