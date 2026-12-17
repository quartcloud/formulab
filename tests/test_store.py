"""Tests for formulab.store — file-based study store (Phase 4: FR-1, FR-10, NFR-4).

The store is the persistence layer behind ``formulab study`` / ``formulab
results ingest`` / ``formulab optimize --study``: one directory per study under
a root (FORMULAB_HOME env var, default ~/.formulab/studies), holding spec.json,
status.json, runs.jsonl (append-only audit log) and iterations.jsonl.
"""

import json
from pathlib import Path

import pytest

from formulab import store
from formulab.dataset import Run
from formulab.spec import (
    CategoricalSpec,
    PredictorSpec,
    ResponseSpec,
    StudySpec,
    SumGroup,
    spec_from_dict,
)

SPEC_DICT = {
    "name": "quad",
    "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
    "responses": [{"name": "y"}],
}


def _spec():
    return spec_from_dict(SPEC_DICT)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))


# --------------------------------------------------------------------------- #
# studies_root / name safety
# --------------------------------------------------------------------------- #


def test_studies_root_follows_env(monkeypatch, tmp_path):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "h"))
    assert store.studies_root() == tmp_path / "h" / "studies"
    monkeypatch.delenv("FORMULAB_HOME", raising=False)
    assert store.studies_root() == Path.home() / ".formulab" / "studies"


@pytest.mark.parametrize(
    "bad", ["", "   ", "../evil", "a/b", "a\\b", ".", "..", "x\x00y"]
)
def test_create_study_rejects_unsafe_names(bad):
    with pytest.raises(ValueError):
        store.create_study(bad, _spec())


# --------------------------------------------------------------------------- #
# create / load
# --------------------------------------------------------------------------- #


def test_create_study_writes_spec_and_status():
    path = store.create_study("s1", _spec())
    assert path.is_dir()
    assert json.loads((path / "spec.json").read_text())["name"] == "quad"
    status = json.loads((path / "status.json").read_text())
    assert status["archived"] is False


def test_create_study_rejects_duplicate_name():
    store.create_study("s1", _spec())
    with pytest.raises(ValueError, match="already exists"):
        store.create_study("s1", _spec())


def test_load_spec_roundtrips_full_spec():
    spec = StudySpec(
        name="rt",
        predictors=(
            PredictorSpec("x", 0, 1),
            CategoricalSpec("c", levels=("lo", "hi"), ordered=True),
        ),
        responses=(
            ResponseSpec(
                "y", direction="minimize", role="monitor", weight=2.0,
                target=5.0, band=1.0, units="u",
            ),
        ),
        sum_groups=(SumGroup("g", ("x",), 1.0),),
    )
    store.create_study("rt", spec)
    assert store.load_spec("rt") == spec


def test_append_runs_records_budget_violations_silently(tmp_path):
    # Chris 2026-12-09: sparsity/cardinality are input constraints on the
    # optimization and exploration — observed runs are never rejected for
    # violating them, on any store write path.
    spec = spec_from_dict(
        {
            "name": "sparse",
            "predictors": [
                {"name": "x", "min": 0.0, "max": 1.0},
                {"name": "z", "min": 0.0, "max": 1.0},
            ],
            "responses": [{"name": "y"}],
            "sparsity_budget": 1,
        }
    )
    store.create_study("sparse", spec)
    store.append_runs(
        "sparse",
        [
            Run("r1", {"x": 0.5, "z": 0.5}, {"y": 1.0}),  # two active > budget 1
            Run("r2", {"x": 0.5, "z": 0.0}, {"y": 1.0}),  # one active
        ],
    )
    eff = {r.run_id: r for r in store.effective_runs("sparse")}
    assert len(eff) == 2
    train = store.training_runs("sparse")
    assert len(train) == 2


def test_load_spec_missing_study_raises():
    with pytest.raises(ValueError, match="not found"):
        store.load_spec("ghost")


# --------------------------------------------------------------------------- #
# runs: append, effective (last-wins), training
# --------------------------------------------------------------------------- #


def test_append_runs_and_effective_runs_last_wins():
    store.create_study("s1", _spec())
    store.append_runs("s1", [Run("r1", {"x": 0.5}, {"y": 1.0})])
    store.append_runs("s1", [Run("r1", {"x": 0.5}, {"y": 2.0})])
    eff = {r.run_id: r for r in store.effective_runs("s1")}
    assert len(eff) == 1
    assert eff["r1"].responses["y"] == 2.0
    # the audit log keeps both lines (immutable history, NFR-4)
    lines = (store.study_dir("s1") / "runs.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2


def test_append_runs_validates_predictors_against_spec():
    store.create_study("s1", _spec())
    with pytest.raises(ValueError):
        store.append_runs("s1", [Run("r1", {"x": 5.0}, {"y": 1.0})])
    with pytest.raises(ValueError):
        store.append_runs("s1", [Run("r1", {}, {"y": 1.0})])


def test_append_runs_rejects_completed_without_responses():
    store.create_study("s1", _spec())
    with pytest.raises(ValueError):
        store.append_runs("s1", [Run("r1", {"x": 0.5}, {"y": None}, status="completed")])


def test_append_runs_allows_pending_and_failed_without_responses():
    store.create_study("s1", _spec())
    store.append_runs(
        "s1",
        [
            Run("p1", {"x": 0.5}, {}, status="pending"),
            Run("f1", {"x": 0.6}, {}, status="failed"),
        ],
    )
    eff = {r.run_id: r for r in store.effective_runs("s1")}
    assert set(eff) == {"p1", "f1"}


def test_training_runs_excludes_failed_and_pending():
    store.create_study("s1", _spec())
    store.append_runs(
        "s1",
        [
            Run("c", {"x": 0.1}, {"y": 1.0}, status="completed"),
            Run("f", {"x": 0.2}, {}, status="failed"),
            Run("p", {"x": 0.3}, {}, status="pending"),
        ],
    )
    assert [r.run_id for r in store.training_runs("s1")] == ["c"]


# --------------------------------------------------------------------------- #
# results ingestion (FR-10)
# --------------------------------------------------------------------------- #


def test_ingest_csv_matches_pending_by_run_id_and_derives_status(tmp_path):
    store.create_study("s1", _spec())
    store.append_runs(
        "s1",
        [
            Run("r9", {"x": 0.2}, {}, status="pending"),
            Run("r8", {"x": 0.4}, {}, status="pending"),
        ],
    )
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,y\nr9,1.5\nr8,\n")  # r8 comes back failed
    summary = store.ingest_csv("s1", csv)
    assert summary.n_appended == 2
    assert summary.n_failed == 1
    train = store.training_runs("s1")
    assert {r.run_id for r in train} == {"r9"}
    assert train[0].responses["y"] == 1.5
    # history retains the pending lines too (audit trail)
    lines = (store.study_dir("s1") / "runs.jsonl").read_text().strip().splitlines()
    assert len(lines) == 4


def test_ingest_csv_uses_predictor_columns_when_present(tmp_path):
    store.create_study("s1", _spec())
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,x,y\nr1,0.6,2.0\n")
    store.ingest_csv("s1", csv)
    eff = {r.run_id: r for r in store.effective_runs("s1")}
    assert eff["r1"].values["x"] == 0.6


def test_ingest_csv_requires_run_id_column(tmp_path):
    store.create_study("s1", _spec())
    csv = tmp_path / "results.csv"
    csv.write_text("x,y\n0.5,1.0\n")
    with pytest.raises(ValueError, match="run_id"):
        store.ingest_csv("s1", csv)


def test_ingest_csv_requires_known_run_id_when_predictors_missing(tmp_path):
    store.create_study("s1", _spec())
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,y\nzz,1.0\n")
    with pytest.raises(ValueError):
        store.ingest_csv("s1", csv)


def test_ingest_csv_missing_file_raises(tmp_path):
    store.create_study("s1", _spec())
    with pytest.raises(ValueError):
        store.ingest_csv("s1", tmp_path / "nope.csv")


def test_ingest_csv_bumps_ingest_counter(tmp_path):
    """P2 loop strip: StudySummary.n_ingests counts successful ingest_csv calls."""
    store.create_study("s1", _spec())
    assert store.list_studies()[0].n_ingests == 0
    csv = tmp_path / "results.csv"
    csv.write_text("run_id,x,y\nr1,0.6,2.0\nr2,0.7,3.0\n")
    store.ingest_csv("s1", csv)
    store.ingest_csv("s1", csv)
    assert store.list_studies()[0].n_ingests == 2


def test_ingest_summary_counts_superseded(tmp_path):
    store.create_study("s1", _spec())
    store.append_runs("s1", [Run("r1", {"x": 0.5}, {"y": 1.0})])
    csv = tmp_path / "res.csv"
    csv.write_text("run_id,x,y\nr1,0.6,2.0\nr2,0.7,3.0\n")
    summary = store.ingest_csv("s1", csv)
    assert summary.n_appended == 2
    assert summary.n_superseded == 1  # r1 replaces an existing effective run
    assert summary.n_failed == 0


# --------------------------------------------------------------------------- #
# seed data (iteration 2: initial dataset, run_id optional)
# --------------------------------------------------------------------------- #

SEED_CSV = "x,y\n0.1,1.0\n0.5,2.0\n0.9,3.0\n"


def _seed_file(tmp_path, text=SEED_CSV, name="seed.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_seed_csv_adds_validated_runs_with_generated_ids(tmp_path):
    store.create_study("s1", _spec())
    s = store.seed_csv("s1", _seed_file(tmp_path))
    assert s.n_appended == 3
    assert s.n_failed == 0
    eff = store.effective_runs("s1")
    assert [r.run_id for r in eff] == ["s00000", "s00001", "s00002"]
    assert eff[0].responses["y"] == 1.0
    assert len(store.training_runs("s1")) == 3
    # the audit trail records where the runs came from
    rec = json.loads((store.study_dir("s1") / "runs.jsonl").read_text().splitlines()[0])
    assert rec["source"].startswith("seed:")


def test_seed_csv_uses_provided_run_id_column(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "run_id,x,y\na,0.1,1.0\nb,0.5,2.0\n")
    store.seed_csv("s1", p)
    assert {r.run_id for r in store.effective_runs("s1")} == {"a", "b"}


def test_seed_csv_rejects_out_of_bounds_predictor(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "x,y\n0.1,1.0\n5.0,2.0\n")
    with pytest.raises(ValueError, match="out of bounds"):
        store.seed_csv("s1", p)
    # atomic: a rejected seed writes nothing
    assert store.effective_runs("s1") == ()


def test_seed_csv_requires_predictor_columns(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "y\n1.0\n")
    with pytest.raises(ValueError, match="missing predictor column"):
        store.seed_csv("s1", p)


def test_seed_csv_missing_response_cell_marks_failed(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "x,y\n0.5,\n0.6,2.0\n")
    s = store.seed_csv("s1", p)
    assert s.n_appended == 2
    assert s.n_failed == 1
    train = store.training_runs("s1")
    assert len(train) == 1


def test_seed_csv_tolerates_extra_columns(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "note,x,y,junk\nhello,0.1,1.0,42\n")
    s = store.seed_csv("s1", p)
    assert s.n_appended == 1
    assert store.effective_runs("s1")[0].values["x"] == 0.1


def test_seed_csv_validates_categorical_levels(tmp_path):
    spec = spec_from_dict(
        {
            "name": "cat",
            "predictors": [
                {"name": "material", "levels": ["A", "B"], "ordered": False},
                {"name": "x", "min": 0.0, "max": 1.0},
            ],
            "responses": [{"name": "y"}],
        }
    )
    store.create_study("cat", spec)
    good = _seed_file(tmp_path, "material,x,y\nA,0.1,1.0\nB,0.5,2.0\n")
    s = store.seed_csv("cat", good)
    assert s.n_appended == 2
    bad = _seed_file(tmp_path, "material,x,y\nC,0.1,1.0\n", name="bad.csv")
    with pytest.raises(ValueError, match="invalid level"):
        store.seed_csv("cat", bad)


def test_seed_csv_blocks_archived_study(tmp_path):
    store.create_study("s1", _spec())
    store.archive_study("s1")
    with pytest.raises(ValueError, match="archived"):
        store.seed_csv("s1", _seed_file(tmp_path))


def test_seed_csv_missing_file_raises(tmp_path):
    store.create_study("s1", _spec())
    with pytest.raises(ValueError, match="not found"):
        store.seed_csv("s1", tmp_path / "nope.csv")


def test_seed_csv_counts_superseded_on_reseed(tmp_path):
    store.create_study("s1", _spec())
    p = _seed_file(tmp_path, "run_id,x,y\na,0.1,1.0\n")
    store.seed_csv("s1", p)
    s = store.seed_csv("s1", p)
    assert s.n_superseded == 1
    assert len(store.effective_runs("s1")) == 1


# --------------------------------------------------------------------------- #
# archive / rename / list (FR-1)
# --------------------------------------------------------------------------- #


def test_archive_blocks_writes_but_not_reads():
    store.create_study("s1", _spec())
    store.archive_study("s1")
    with pytest.raises(ValueError, match="archived"):
        store.append_runs("s1", [Run("r1", {"x": 0.5}, {"y": 1.0})])
    # reads still work on archived studies
    assert store.load_spec("s1").name == "quad"
    with pytest.raises(ValueError, match="archived"):
        store.archive_study("s1")


def test_archive_missing_study_raises():
    with pytest.raises(ValueError, match="not found"):
        store.archive_study("ghost")


def test_rename_study():
    store.create_study("old", _spec())
    store.rename_study("old", "new")
    assert store.load_spec("new").name == "quad"
    with pytest.raises(ValueError, match="not found"):
        store.load_spec("old")
    with pytest.raises(ValueError, match="not found"):
        store.rename_study("old", "other")


def test_rename_onto_existing_raises():
    store.create_study("new", _spec())
    store.create_study("other", _spec())
    with pytest.raises(ValueError, match="already exists"):
        store.rename_study("new", "other")


def test_list_studies_summaries():
    store.create_study("b", _spec())
    store.create_study("a", _spec())
    store.append_runs("a", [Run("r1", {"x": 0.5}, {"y": 1.0})])
    store.append_runs("b", [Run("r1", {"x": 0.5}, {}, status="failed")])
    store.archive_study("b")
    summaries = {s.name: s for s in store.list_studies()}
    assert set(summaries) == {"a", "b"}
    assert summaries["a"].archived is False
    assert summaries["a"].n_runs == 1
    assert summaries["a"].n_failed == 0
    assert summaries["b"].archived is True
    assert summaries["b"].n_runs == 0
    assert summaries["b"].n_failed == 1


def test_list_studies_empty_when_no_home():
    assert store.list_studies() == []


# --------------------------------------------------------------------------- #
# iterations (audit trail, NFR-4)
# --------------------------------------------------------------------------- #


def test_iterations_append_and_order():
    store.create_study("s1", _spec())
    for i in range(3):
        store.append_iteration("s1", {"iteration": i + 1, "seed": 0})
    recs = store.iterations("s1")
    assert [r["iteration"] for r in recs] == [1, 2, 3]
    store.archive_study("s1")
    assert len(store.iterations("s1")) == 3  # archive never touches the audit log


def test_iterations_missing_study_raises():
    with pytest.raises(ValueError, match="not found"):
        store.iterations("ghost")

# --------------------------------------------------------------------------- #
# delete_study (Chris, 2026-12-15): permanent removal — the cleanup path for
# studies that outlived their usefulness
# --------------------------------------------------------------------------- #


def test_delete_study_removes_directory_and_listing():
    store.create_study("keep", _spec())
    store.create_study("gone", _spec())
    store.append_runs("gone", [Run(run_id="r1", values={"x": 0.5}, responses={"y": 1.0})])
    store.delete_study("gone")
    assert [s.name for s in store.list_studies()] == ["keep"]
    assert not (store.studies_root() / "gone").exists()


def test_delete_missing_study_raises_value_error():
    with pytest.raises(ValueError, match="not found"):
        store.delete_study("nope")


def test_delete_archived_study_works():
    store.create_study("gone", _spec())
    store.archive_study("gone")
    store.delete_study("gone")
    assert store.list_studies() == []


# --------------------------------------------------------------------------
# P4: persistent constraint profile (studies/<name>/constraints.json) —
# "sticks until it's changed" (Chris, 2026-12-17)
# --------------------------------------------------------------------------


def test_constraints_roundtrip():
    text = '{"name": "tight-x1", "predictor_min": {"x": 0.5}}'
    store.save_constraints("quad", text)
    assert store.load_constraints("quad") == text
    store.clear_constraints("quad")
    assert store.load_constraints("quad") is None


def test_constraints_unsaved_study_is_none():
    assert store.load_constraints("never_saved") is None


def test_constraints_isolated_per_study():
    store.save_constraints("alpha", '{"name": "a"}')
    store.save_constraints("beta", '{"name": "b"}')
    assert store.load_constraints("alpha") == '{"name": "a"}'
    store.clear_constraints("alpha")
    assert store.load_constraints("alpha") is None
    assert store.load_constraints("beta") == '{"name": "b"}'
