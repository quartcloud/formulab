"""End-to-end CLI tests for the Phase 4 study loop.

Every test drives the real CLI via subprocess with FORMULAB_HOME pointed at a
tmp dir, so these are true black-box checks of:

  formulab study create|list|show|archive|rename
  formulab results ingest NAME --file F
  formulab optimize --study NAME ...
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = {
    "name": "quad",
    "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
    "responses": [{"name": "y"}],
}


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    return h


def _run_cli(*args, home):
    env = {**os.environ, "FORMULAB_HOME": str(home)}
    return subprocess.run(
        [sys.executable, "-m", "formulab"] + [str(a) for a in args],
        capture_output=True, text=True, timeout=300, check=False, env=env,
    )


def _initial_runs_csv(tmp_path, n=25, seed=11):
    """A noisy quadratic training set on [0, 1] (true optimum y=0 at x=0.3)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = -(x - 0.3) ** 2 + rng.normal(0.0, 0.005, n)
    df = pd.DataFrame({"run_id": [f"r{i:03d}" for i in range(n)], "x": x, "y": y})
    path = tmp_path / "initial.csv"
    df.to_csv(path, index=False)
    return path


def _spec_file(tmp_path):
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(SPEC))
    return path


def _iterations(home, name="quad"):
    path = Path(home) / "studies" / name / "iterations.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _runs(home, name="quad"):
    path = Path(home) / "studies" / name / "runs.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- #
# study management
# --------------------------------------------------------------------------- #


def test_study_create_list_show_archive_flow(home):
    r = _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    assert r.returncode == 0, r.stderr
    assert "created study" in r.stdout

    r = _run_cli("study", "list", home=home)
    assert r.returncode == 0, r.stderr
    assert "quad" in r.stdout and "active" in r.stdout

    r = _run_cli("study", "show", "quad", home=home)
    assert r.returncode == 0, r.stderr
    assert "x" in r.stdout and "y" in r.stdout

    r = _run_cli("study", "archive", "quad", home=home)
    assert r.returncode == 0, r.stderr

    r = _run_cli("study", "list", home=home)
    assert "archived" in r.stdout
    # archived studies refuse new runs
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--out", "c.csv", home=home)
    assert r.returncode == 1
    assert "archived" in (r.stderr + r.stdout)


def test_study_list_empty(home):
    r = _run_cli("study", "list", home=home)
    assert r.returncode == 0, r.stderr
    assert "no studies" in r.stdout


def test_study_rename_cli(home):
    _run_cli("study", "create", "old", "--spec", _spec_file(home), home=home)
    r = _run_cli("study", "rename", "old", "new", home=home)
    assert r.returncode == 0, r.stderr
    r = _run_cli("study", "list", home=home)
    assert "new" in r.stdout and "old" not in r.stdout
    r = _run_cli("study", "show", "new", home=home)
    assert r.returncode == 0, r.stderr


def test_optimize_study_missing_study_exit_1(home):
    r = _run_cli("optimize", "--study", "ghost", "--n", "3", "--out", "c.csv", home=home)
    assert r.returncode == 1
    assert "not found" in r.stderr


def test_optimize_study_mutually_exclusive_with_spec(home):
    r = _run_cli(
        "optimize", "--study", "quad", "--spec", _spec_file(home),
        "--n", "3", "--out", "c.csv", home=home,
    )
    assert r.returncode == 1
    assert "mutually exclusive" in (r.stderr + r.stdout)


def test_optimize_study_without_completed_runs_exit_1(home):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--out", "c.csv", home=home)
    assert r.returncode == 1
    assert "completed runs" in (r.stderr + r.stdout)


# --------------------------------------------------------------------------- #
# the full loop: create -> ingest -> optimize -> ingest -> optimize
# --------------------------------------------------------------------------- #


def test_full_workflow_loop(home, tmp_path):
    home = Path(home)
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(tmp_path), home=home)

    # round 1: propose candidates from the 25 ingested runs
    c1 = tmp_path / "cand1.csv"
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "0",
                  "--out", c1, home=home)
    assert r.returncode == 0, r.stderr
    assert c1.exists()
    df1 = pd.read_csv(c1)
    assert len(df1) == 3
    # candidate run ids are iteration-prefixed (unique across loop iterations)
    assert all(str(rid).startswith("it001-") for rid in df1["run_id"])
    # pending candidate runs landed in the study history
    assert sum(1 for r_ in _runs(home) if r_["status"] == "pending") == 3
    # one iteration logged
    iters = _iterations(home)
    assert len(iters) == 1
    assert iters[0]["iteration"] == 1
    assert iters[0]["seed"] == 0
    assert iters[0]["version"]
    assert iters[0]["config_hash"]
    assert iters[0]["best_observed"]

    # round 2: lab results come back for the proposed run ids (+ one failure)
    results = tmp_path / "results2.csv"
    rows = []
    for _, row in df1.iterrows():
        rows.append({"run_id": row["run_id"], "y": -(row["x"] - 0.3) ** 2})
    rows.append({"run_id": "it001-c001", "y": ""})  # failed measurement, same id
    pd.DataFrame(rows).to_csv(results, index=False)
    r = _run_cli("results", "ingest", "quad", "--file", results, home=home)
    assert r.returncode == 0, r.stderr

    # second optimize sees the new data; ids are it002-* (no collision)
    c2 = tmp_path / "cand2.csv"
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "1",
                  "--out", c2, home=home)
    assert r.returncode == 0, r.stderr
    df2 = pd.read_csv(c2)
    assert all(str(rid).startswith("it002-") for rid in df2["run_id"])
    iters = _iterations(home)
    assert len(iters) == 2
    assert iters[1]["iteration"] == 2
    assert iters[1]["seed"] == 1


def test_optimize_study_seed_determinism(home, tmp_path):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(tmp_path), home=home)
    c1 = tmp_path / "a.csv"
    c2 = tmp_path / "b.csv"
    r1 = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "7", "--out", c1, home=home)
    r2 = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "7", "--out", c2, home=home)
    assert r1.returncode == 0, r1.stderr
    assert r2.returncode == 0, r2.stderr
    a = pd.read_csv(c1)
    b = pd.read_csv(c2)
    assert list(a["x"]) == list(b["x"])  # NFR-1: same seed -> same candidates


def test_optimize_study_config_hash_excludes_seed(home, tmp_path):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(tmp_path), home=home)
    _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "0",
             "--out", tmp_path / "a.csv", home=home)
    _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "1",
             "--out", tmp_path / "b.csv", home=home)
    iters = _iterations(home)
    assert len(iters) == 2
    # config hash covers spec+config, not the seed; seed is recorded separately
    assert iters[0]["config_hash"] == iters[1]["config_hash"]
    assert iters[0]["seed"] == 0 and iters[1]["seed"] == 1


# --------------------------------------------------------------------------- #
# results ingestion errors
# --------------------------------------------------------------------------- #


def test_results_ingest_validation_error(home, tmp_path):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,x,y\nr1,5.0,1.0\n")  # x out of bounds
    r = _run_cli("results", "ingest", "quad", "--file", bad, home=home)
    assert r.returncode == 1
    assert r.stderr.strip()


def test_results_ingest_missing_file_exit_1(home):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    r = _run_cli("results", "ingest", "quad", "--file", "/nonexistent/x.csv", home=home)
    assert r.returncode == 1


def test_results_ingest_missing_study_exit_1(home, tmp_path):
    f = tmp_path / "r.csv"
    f.write_text("run_id,y\nr1,1.0\n")
    r = _run_cli("results", "ingest", "ghost", "--file", f, home=home)
    assert r.returncode == 1
    assert "not found" in r.stderr


# --------------------------------------------------------------------------- #
# regression: the stateless optimize path is untouched
# --------------------------------------------------------------------------- #


def test_stateless_optimize_still_works(home, tmp_path):
    data = tmp_path / "d.csv"
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, 25)
    pd.DataFrame({"run_id": [f"r{i}" for i in range(25)], "x": x,
                  "y": -(x - 0.3) ** 2}).to_csv(data, index=False)
    r = _run_cli("optimize", "--spec", _spec_file(home), "--data", data,
                  "--n", "3", "--seed", "0", "--out", tmp_path / "o.csv", home=home)
    assert r.returncode == 0, r.stderr
    out = pd.read_csv(tmp_path / "o.csv")
    assert len(out) == 3

# --------------------------------------------------------------------------- #
# cv_r2 persistence in iteration records (M5: model-performance visibility)
# --------------------------------------------------------------------------- #


def test_optimize_study_records_cv_r2_in_iteration(home, tmp_path):
    """Every optimize iteration persists per-response CV R2 in the record so the
    webapp can show model performance over time (NaN -> None for JSON cleanliness).
    """
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "0",
                  "--out", home / "c1.csv", home=home)
    assert r.returncode == 0, r.stderr
    iters = _iterations(home)
    assert len(iters) == 1
    cv = iters[0]["cv_r2"]
    assert set(cv) == {"y"}
    # a learnable quadratic signal on 25 points: CV R2 should be high
    assert isinstance(cv["y"], float) and cv["y"] > 0.5


def test_optimize_study_cv_r2_none_below_four_runs(home, tmp_path):
    """CV R2 is undefined with fewer than 4 training rows; the record must
    store None rather than a NaN literal."""
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home, n=3), home=home)
    r = _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "0",
                  "--out", home / "c1.csv", home=home)
    assert r.returncode == 0, r.stderr
    iters = _iterations(home)
    assert iters[0]["cv_r2"]["y"] is None


# --------------------------------------------------------------------------- #
# study export (NFR-3: no lock-in — full study export as CSV/JSON)
# --------------------------------------------------------------------------- #


def test_study_export_json_bundle_roundtrip(home, tmp_path):
    """JSON export is the lossless archive: spec + effective runs + iterations."""
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    _run_cli("optimize", "--study", "quad", "--n", "3", "--seed", "0",
              "--out", home / "c1.csv", home=home)
    out = home / "export.json"
    r = _run_cli("study", "export", "quad", "--format", "json", "--out", out, home=home)
    assert r.returncode == 0, r.stderr
    bundle = json.loads(out.read_text())
    assert bundle["study"] == "quad"
    assert bundle["archived"] is False
    assert bundle["spec"]["name"] == "quad"
    assert len(bundle["runs"]) == 28  # 25 ingested + 3 pending candidates from optimize
    assert len(bundle["iterations"]) == 1
    assert "cv_r2" in bundle["iterations"][0]
    assert {run["run_id"] for run in bundle["runs"]} == (
        {f"r{i:03d}" for i in range(25)} | {f"it001-c{i:03d}" for i in range(1, 4)}
    )


def test_study_export_csv_runs_table_roundtrip(home, tmp_path):
    """CSV export is the flat runs table; it re-ingests into a fresh study."""
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    out = home / "runs_export.csv"
    r = _run_cli("study", "export", "quad", "--format", "csv", "--out", out, home=home)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert list(df.columns) == ["run_id", "status", "x", "y"]
    assert len(df) == 25
    _run_cli("study", "create", "quad2", "--spec", _spec_file(home), home=home)
    r = _run_cli("results", "ingest", "quad2", "--file", out, home=home)
    assert r.returncode == 0, r.stderr
    lines = (home / "studies" / "quad2" / "runs.jsonl").read_text().splitlines()
    by_id = {json.loads(line)["run_id"]: json.loads(line) for line in lines}
    assert len(by_id) == 25
    for _, row in df.iterrows():
        rec = by_id[str(row["run_id"])]
        assert rec["values"]["x"] == pytest.approx(row["x"])
        assert rec["responses"]["y"] == pytest.approx(row["y"])


def test_study_export_archived_study_allowed(home, tmp_path):
    """Export is read-only: archived studies export fine, flagged archived."""
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    _run_cli("study", "archive", "quad", home=home)
    out = home / "archived.json"
    r = _run_cli("study", "export", "quad", "--format", "json", "--out", out, home=home)
    assert r.returncode == 0, r.stderr
    bundle = json.loads(out.read_text())
    assert bundle["archived"] is True


def test_study_export_missing_study_exit_1(home, tmp_path):
    r = _run_cli("study", "export", "nope", "--format", "json",
                  "--out", home / "x.json", home=home)
    assert r.returncode == 1
    assert "not found" in r.stderr


def test_study_export_empty_study_has_header_only_csv(home, tmp_path):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    out = home / "empty.csv"
    r = _run_cli("study", "export", "quad", "--format", "csv", "--out", out, home=home)
    assert r.returncode == 0, r.stderr
    df = pd.read_csv(out)
    assert list(df.columns) == ["run_id", "status", "x", "y"]
    assert len(df) == 0
    outj = home / "empty.json"
    r = _run_cli("study", "export", "quad", "--format", "json", "--out", outj, home=home)
    assert r.returncode == 0, r.stderr
    bundle = json.loads(outj.read_text())
    assert bundle["runs"] == []
    assert bundle["iterations"] == []


def test_study_export_defaults_to_json_format(home, tmp_path):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    out = home / "default.json"
    r = _run_cli("study", "export", "quad", "--out", out, home=home)
    assert r.returncode == 0, r.stderr
    bundle = json.loads(out.read_text())
    assert bundle["study"] == "quad"


# --------------------------------------------------------------------------- #
# study delete (Chris, 2026-12-15)
# --------------------------------------------------------------------------- #


def test_study_delete_cli_flow(home):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    r = _run_cli("study", "delete", "quad", home=home)
    assert r.returncode == 0, r.stderr
    assert "deleted" in r.stdout
    r = _run_cli("study", "list", home=home)
    assert "quad" not in r.stdout
    # deleting a missing study is a clean error, not a traceback
    r = _run_cli("study", "delete", "quad", home=home)
    assert r.returncode == 1
    assert "not found" in (r.stderr + r.stdout).lower()


def test_study_delete_archived_study_cli(home):
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("study", "archive", "quad", home=home)
    r = _run_cli("study", "delete", "quad", home=home)
    assert r.returncode == 0, r.stderr
