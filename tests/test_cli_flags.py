"""Tests for formulab.cli new flags: --n-explore, --weights, --constraints,
--rounding, --sparsity-budget, --sparsity-explore/--no-sparsity-explore."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "formulab"] + list(args),
        capture_output=True, text=True, timeout=300, check=False,
    )


def _write(tmp_path, spec, rows):
    (tmp_path / "study.json").write_text(json.dumps(spec))
    (tmp_path / "runs.csv").write_text(rows)

def _quad(tmp_path):
    spec = {"name": "q", "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
            "responses": [{"name": "y"}]}
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0.0, 1.0, 25))
    y = -(x - 0.4) ** 2 + rng.normal(0.0, 0.004, 25)
    rows = "run_id,x,y\n" + "\n".join(f"r{i},{xi:.6f},{yi:.6f}" for i, (xi, yi) in enumerate(zip(x, y)))
    _write(tmp_path, spec, rows + "\n")


def test_n_explore_adds_explore_rows(tmp_path):
    _quad(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--n-explore", "2", "--seed", "1", "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    kinds = set(frame["kind"])
    assert "optimal" in kinds and "explore" in kinds
    assert (frame["kind"] == "explore").sum() == 2


def _two_response(tmp_path):
    spec = {"name": "t",
            "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
            "responses": [{"name": "y"}, {"name": "z"}]}
    rng = np.random.default_rng(7)
    x = np.sort(rng.uniform(0.0, 1.0, 25))
    y = -(x - 0.3) ** 2 + rng.normal(0.0, 0.004, 25)
    z = (x - 0.7) ** 2 * -1 + rng.normal(0.0, 0.004, 25)
    rows = "run_id,x,y,z\n" + "\n".join(f"r{i},{xi:.6f},{yi:.6f},{zi:.6f}" for i, (xi, yi, zi) in enumerate(zip(x, y, z)))
    _write(tmp_path, spec, rows + "\n")


def test_weights_flag_changes_multiobjective_pick(tmp_path):
    _two_response(tmp_path)
    out1 = tmp_path / "w1.csv"
    out2 = tmp_path / "w2.csv"
    base = ["optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
            "--n", "1", "--seed", "4"]
    r1 = _run_cli(*base, "--weights", "y=3.0,z=1.0", "--out", str(out1))
    assert r1.returncode == 0, r1.stderr
    r2 = _run_cli(*base, "--weights", "y=1.0,z=3.0", "--out", str(out2))
    assert r2.returncode == 0, r2.stderr
    x1 = pd.read_csv(out1)["x"].iloc[0]
    x2 = pd.read_csv(out2)["x"].iloc[0]
    # y peaks near 0.3, z near 0.7: weighting one heavily should shift the pick
    assert abs(x1 - x2) > 0.15, f"weights had no effect: {x1} vs {x2}"


def _sum_study(tmp_path):
    spec = {"name": "s",
            "predictors": [{"name": "a", "min": 0.0, "max": 8.0}, {"name": "b", "min": 0.0, "max": 8.0}],
            "responses": [{"name": "y"}],
            "sum_groups": [{"name": "g", "members": ["a", "b"], "cap": 9.0}]}
    rng = np.random.default_rng(11)
    a = rng.uniform(0.5, 7.0, 24)
    b = np.clip(rng.uniform(0.5, 8.0, 24), None, 9.0 - a - 0.3)
    y = a + rng.normal(0.0, 0.1, 24)
    rows = "run_id,a,b,y\n" + "\n".join(f"r{i},{ai:.6f},{bi:.6f},{yi:.6f}" for i, (ai, bi, yi) in enumerate(zip(a, b, y)))
    _write(tmp_path, spec, rows + "\n")


def test_constraints_flag_filters_pool(tmp_path):
    _sum_study(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "3", "--seed", "2",
                  "--constraints", json.dumps({"name": "c1", "predictor_max": {"a": 3.0}}),
                  "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    assert (frame["a"] <= 3.0 + 1e-9).all()


def test_rounding_flag_snaps_values(tmp_path):
    _sum_study(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "3", "--seed", "2",
                  "--rounding", json.dumps({"a": 0.5, "b": 0.25}),
                  "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    for v in frame["a"]:
        assert abs(v / 0.5 - round(v / 0.5)) < 1e-9, f"a={v} not on grid"
    for v in frame["b"]:
        assert abs(v / 0.25 - round(v / 0.25)) < 1e-9, f"b={v} not on grid"


def test_impossible_constraint_fails_cleanly(tmp_path):
    _sum_study(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "2",
                  "--constraints", json.dumps({"name": "impossible", "predictor_max": {"a": -1.0}}),
                  "--out", str(out))
    assert r.returncode != 0


def test_cli_model_gp_has_no_member_columns(tmp_path):
    """Default --model gp keeps the M2 output schema (no per-member columns)."""
    _quad(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "1", "--out", str(out))
    assert r.returncode == 0, r.stderr
    cols = set(pd.read_csv(out).columns)
    assert not any("__" in c for c in cols), f"gp mode leaked member columns: {sorted(cols)}"


def test_cli_model_ensemble_adds_member_columns(tmp_path):
    """--model ensemble reports per-kernel-family predictions side by side."""
    _quad(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "1", "--model", "ensemble", "--out", str(out))
    assert r.returncode == 0, r.stderr
    cols = set(pd.read_csv(out).columns)
    for fam in ("matern52", "matern32", "rbf"):
        assert f"y_mean__{fam}" in cols, f"missing mean column for {fam}: {sorted(cols)}"
        assert f"y_std__{fam}" in cols, f"missing std column for {fam}: {sorted(cols)}"


def test_cli_model_ensemble_rf_adds_rf_column(tmp_path):
    """--model ensemble+rf adds the random-forest second opinion columns."""
    _quad(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "1", "--model", "ensemble+rf", "--out", str(out))
    assert r.returncode == 0, r.stderr
    cols = set(pd.read_csv(out).columns)
    assert "y_mean__rf" in cols and "y_std__rf" in cols


def test_cli_model_invalid_choice_rejected(tmp_path):
    _quad(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "1", "--model", "bogus", "--out", str(out))
    assert r.returncode != 0


def _sparse3(tmp_path):
    """Three-predictor study; observed runs keep exactly one predictor active."""
    spec = {"name": "s3",
            "predictors": [{"name": "a", "min": 0.0, "max": 10.0},
                           {"name": "b", "min": 0.0, "max": 10.0},
                           {"name": "c", "min": 0.0, "max": 10.0}],
            "responses": [{"name": "y"}]}
    rng = np.random.default_rng(5)
    rows = ["run_id,a,b,c,y"]
    for i in range(24):
        a = b = c = 0.0
        if i % 3 == 0:
            a = rng.uniform(1.0, 10.0)
        elif i % 3 == 1:
            b = rng.uniform(1.0, 10.0)
        else:
            c = rng.uniform(1.0, 10.0)
        y = a + b + c + rng.normal(0.0, 0.1)
        rows.append(f"r{i},{a:.6f},{b:.6f},{c:.6f},{y:.6f}")
    _write(tmp_path, spec, "\n".join(rows) + "\n")


def _active_counts(frame):
    return (frame[["a", "b", "c"]] != 0.0).sum(axis=1)


def test_sparsity_budget_flag_sparsifies_optimal_rows(tmp_path):
    _sparse3(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "3", "--n-explore", "2", "--seed", "1",
                  "--sparsity-budget", "1", "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    optimal = frame[frame["kind"] == "optimal"]
    assert ( _active_counts(optimal) <= 1 ).all()
    # default: exploratory picks follow the study's sparsity setting
    explore = frame[frame["kind"] == "explore"]
    assert (_active_counts(explore) <= 1).all()


def test_sparsity_explore_flag_honors_budget(tmp_path):
    _sparse3(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "3", "--n-explore", "2", "--seed", "1",
                  "--sparsity-budget", "1", "--sparsity-explore", "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    explore = frame[frame["kind"] == "explore"]
    assert (_active_counts(explore) <= 1).all()


def test_no_sparsity_explore_overrides_spec_true(tmp_path):
    _sparse3(tmp_path)
    spec = json.loads((tmp_path / "study.json").read_text())
    spec["sparsity_explore"] = True
    (tmp_path / "study.json").write_text(json.dumps(spec))
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "3", "--n-explore", "2", "--seed", "1",
                  "--sparsity-budget", "1", "--no-sparsity-explore", "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    explore = frame[frame["kind"] == "explore"]
    # --no-sparsity-explore forces the two-pool default despite the spec flag
    assert (_active_counts(explore) == 3).all()


def test_sparsity_budget_zero_rejected(tmp_path):
    _sparse3(tmp_path)
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--spec", str(tmp_path / "study.json"), "--data", str(tmp_path / "runs.csv"),
                  "--n", "2", "--seed", "1", "--sparsity-budget", "0", "--out", str(out))
    assert r.returncode != 0
    assert "sparsity budget must be >= 1" in r.stderr


def test_study_path_budget_dense_explore_appends_pending(tmp_path, monkeypatch):
    """A budgeted study with dense explore picks (opted out via
    --no-sparsity-explore) must not crash the study path: pending proposal
    rows are audit records, not observations, so the gate exempts them."""
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    spec = {"name": "s3",
            "predictors": [{"name": "a", "min": 0.0, "max": 10.0},
                           {"name": "b", "min": 0.0, "max": 10.0},
                           {"name": "c", "min": 0.0, "max": 10.0}],
            "responses": [{"name": "y"}],
            "sparsity_budget": 1}
    (tmp_path / "study.json").write_text(json.dumps(spec))
    rng = np.random.default_rng(5)
    rows = ["run_id,a,b,c,y"]
    for i in range(24):
        a = b = c = 0.0
        if i % 3 == 0:
            a = rng.uniform(1.0, 10.0)
        elif i % 3 == 1:
            b = rng.uniform(1.0, 10.0)
        else:
            c = rng.uniform(1.0, 10.0)
        y = a + b + c + rng.normal(0.0, 0.1)
        rows.append(f"r{i},{a:.6f},{b:.6f},{c:.6f},{y:.6f}")
    (tmp_path / "runs.csv").write_text("\n".join(rows) + "\n")

    r = _run_cli("study", "create", "s3", "--spec", str(tmp_path / "study.json"))
    assert r.returncode == 0, r.stderr
    r = _run_cli("results", "ingest", "s3", "--file", str(tmp_path / "runs.csv"))
    assert r.returncode == 0, r.stderr
    out = tmp_path / "c.csv"
    r = _run_cli("optimize", "--study", "s3", "--n", "3", "--n-explore", "2",
                  "--seed", "1", "--no-sparsity-explore", "--out", str(out))
    assert r.returncode == 0, r.stderr
    frame = pd.read_csv(out)
    optimal = frame[frame["kind"] == "optimal"]
    assert (_active_counts(optimal) <= 1).all()
    # two-pool default: explore picks ignore the budget (dense)
    explore = frame[frame["kind"] == "explore"]
    assert (_active_counts(explore) == 3).all()
