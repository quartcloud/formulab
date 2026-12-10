"""End-to-end CLI tests: formula (computed/deterministic) responses.

Formula responses must skip GP/ensemble fitting entirely and be served by
FormulaModel (exact prediction, std = 0) through the full optimize pipeline —
stateless (--spec/--data) and persisted (--study) paths alike.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def _run_cli(*args, env=None):
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(
        [sys.executable, "-m", "formulab"] + [str(a) for a in args],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=full_env,
    )


# cost = 2*x1 + 3*x2 (exact, deterministic); yield = noisy GP-fit response
FORMULA_SPEC = {
    "name": "mix",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
    ],
    "responses": [
        {"name": "cost", "formula": "2*x1 + 3*x2", "direction": "minimize"},
        {"name": "yield", "direction": "maximize"},
    ],
}

PURE_FORMULA_SPEC = {
    "name": "pure",
    "predictors": [
        {"name": "x1", "min": 0.0, "max": 10.0},
        {"name": "x2", "min": 0.0, "max": 10.0},
    ],
    "responses": [
        {"name": "cost", "formula": "2*x1 + 3*x2", "direction": "minimize"},
    ],
}


def _mixed_runs_csv(tmp_path, n=20, seed=3):
    """Predictors + yield only — cost is a formula and must be computed by
    the pipeline, not supplied (ingest-time enrichment covers that; here we
    exercise the stateless --data path which loads via formulab.io.load_runs
    and so is NOT auto-enriched — callers must supply all response columns
    in stateless mode)."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 10.0, n)
    cost = 2 * x1 + 3 * x2
    yld = -((x1 - 5) ** 2) - ((x2 - 5) ** 2) + rng.normal(0.0, 0.01, n)
    df = pd.DataFrame(
        {"run_id": [f"r{i:03d}" for i in range(n)], "x1": x1, "x2": x2, "cost": cost, "yield": yld}
    )
    path = tmp_path / "runs.csv"
    df.to_csv(path, index=False)
    return path


def test_stateless_optimize_formula_response_is_exact(tmp_path):
    """cost predictions for a formula response must equal the formula exactly,
    and its predicted std must be 0 for every candidate."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(FORMULA_SPEC))
    data_path = _mixed_runs_csv(tmp_path)
    out = tmp_path / "cands.csv"

    r = _run_cli(
        "optimize",
        "--spec", str(spec_path),
        "--data", str(data_path),
        "--n", "4",
        "--seed", "0",
        "--out", str(out),
    )
    assert r.returncode == 0, r.stderr

    frame = pd.read_csv(out)
    assert len(frame) == 4
    expected = 2 * frame["x1"] + 3 * frame["x2"]
    np.testing.assert_allclose(frame["cost_mean"].to_numpy(), expected.to_numpy(), atol=1e-6)
    assert np.all(frame["cost_std"].to_numpy() == 0.0)
    # the GP-fit response must still have genuine (non-zero) predictive std
    assert np.any(frame["yield_std"].to_numpy() > 0.0)


def test_stateless_optimize_pure_formula_study(tmp_path):
    """A study with only a formula response must not crash: no GP is fit at
    all, candidates still generate, and cv report shows r2=1.0."""
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(PURE_FORMULA_SPEC))
    rng = np.random.default_rng(1)
    n = 15
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 10.0, n)
    df = pd.DataFrame(
        {
            "run_id": [f"r{i:03d}" for i in range(n)],
            "x1": x1,
            "x2": x2,
            "cost": 2 * x1 + 3 * x2,
        }
    )
    data_path = tmp_path / "runs.csv"
    df.to_csv(data_path, index=False)
    out = tmp_path / "cands.csv"

    r = _run_cli(
        "optimize",
        "--spec", str(spec_path),
        "--data", str(data_path),
        "--n", "3",
        "--seed", "0",
        "--out", str(out),
    )
    assert r.returncode == 0, r.stderr
    assert "cv R\u00b2 cost: 1.000" in r.stdout

    frame = pd.read_csv(out)
    assert len(frame) == 3
    expected = 2 * frame["x1"] + 3 * frame["x2"]
    np.testing.assert_allclose(frame["cost_mean"].to_numpy(), expected.to_numpy(), atol=1e-6)


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    h.mkdir()
    return h


def test_study_optimize_formula_response_ingest_and_candidates(tmp_path, home):
    """Persisted --study path: formula response enriched at ingest, exact
    predictions on the generated candidate batch, pending runs recorded with
    cost left unset (computed later at the next results ingest)."""
    env = {"FORMULAB_HOME": str(home)}
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(FORMULA_SPEC))

    r = _run_cli("study", "create", "mix", "--spec", str(spec_path), env=env)
    assert r.returncode == 0, r.stderr

    rng = np.random.default_rng(7)
    n = 20
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 10.0, n)
    yld = -((x1 - 5) ** 2) - ((x2 - 5) ** 2) + rng.normal(0.0, 0.01, n)
    # deliberately omit `cost` — it is a formula response, enrichment must
    # compute it at ingest time.
    df = pd.DataFrame(
        {"run_id": [f"r{i:03d}" for i in range(n)], "x1": x1, "x2": x2, "yield": yld}
    )
    results_path = tmp_path / "results.csv"
    df.to_csv(results_path, index=False)

    r = _run_cli("results", "ingest", "mix", "--file", str(results_path), env=env)
    assert r.returncode == 0, r.stderr

    out = tmp_path / "cands.csv"
    r = _run_cli(
        "optimize", "--study", "mix", "--n", "3", "--seed", "0", "--out", str(out), env=env
    )
    assert r.returncode == 0, r.stderr

    frame = pd.read_csv(out)
    assert len(frame) == 3
    expected = 2 * frame["x1"] + 3 * frame["x2"]
    np.testing.assert_allclose(frame["cost_mean"].to_numpy(), expected.to_numpy(), atol=1e-6)
    assert np.all(frame["cost_std"].to_numpy() == 0.0)

    # pending candidate runs were recorded with cost left as None (not
    # enriched — enrich_run only computes for completed/failed runs).
    runs_jsonl = (home / "studies" / "mix" / "runs.jsonl").read_text().splitlines()
    pending = [json.loads(line) for line in runs_jsonl if json.loads(line)["status"] == "pending"]
    assert len(pending) == 3
    assert all(p["responses"]["cost"] is None for p in pending)


def test_study_optimize_mixed_formula_and_gp_skips_warm_start_cleanly(tmp_path, home):
    """A study mixing a formula response and a GP-fit response must not
    crash on warm-start bookkeeping (FormulaModel has no .theta)."""
    env = {"FORMULAB_HOME": str(home)}
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(FORMULA_SPEC))
    r = _run_cli("study", "create", "mix", "--spec", str(spec_path), env=env)
    assert r.returncode == 0, r.stderr

    rng = np.random.default_rng(9)
    n = 20
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 10.0, n)
    yld = -((x1 - 5) ** 2) - ((x2 - 5) ** 2) + rng.normal(0.0, 0.01, n)
    df = pd.DataFrame(
        {"run_id": [f"r{i:03d}" for i in range(n)], "x1": x1, "x2": x2, "yield": yld}
    )
    results_path = tmp_path / "results.csv"
    df.to_csv(results_path, index=False)
    r = _run_cli("results", "ingest", "mix", "--file", str(results_path), env=env)
    assert r.returncode == 0, r.stderr

    out1 = tmp_path / "c1.csv"
    r = _run_cli("optimize", "--study", "mix", "--n", "2", "--seed", "0", "--out", str(out1), env=env)
    assert r.returncode == 0, r.stderr

    # a second iteration (would attempt warm-start from iteration 1's theta)
    out2 = tmp_path / "c2.csv"
    r = _run_cli("optimize", "--study", "mix", "--n", "2", "--seed", "0", "--out", str(out2), env=env)
    assert r.returncode == 0, r.stderr

    iterations_path = home / "studies" / "mix" / "iterations.jsonl"
    iterations = [json.loads(line) for line in iterations_path.read_text().splitlines()]
    assert len(iterations) == 2
    # theta_map is None whenever any model lacks .theta (formula models do)
    assert iterations[0]["theta"] is None
    assert iterations[1]["theta"] is None


def test_study_optimize_records_cv_r2_for_formula_response(tmp_path, home):
    """Formula responses are exact by construction: cv_r2 must record 1.0 for
    them, and a real CV number for the GP-fit response."""
    env = {"FORMULAB_HOME": str(home)}
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(FORMULA_SPEC))

    r = _run_cli("study", "create", "mix", "--spec", str(spec_path), env=env)
    assert r.returncode == 0, r.stderr

    rng = np.random.default_rng(7)
    n = 20
    x1 = rng.uniform(0.0, 10.0, n)
    x2 = rng.uniform(0.0, 10.0, n)
    yld = -((x1 - 5) ** 2) - ((x2 - 5) ** 2) + rng.normal(0.0, 0.01, n)
    df = pd.DataFrame({"run_id": [f"r{i:03d}" for i in range(n)], "x1": x1, "x2": x2, "yield": yld})
    results_path = tmp_path / "results.csv"
    df.to_csv(results_path, index=False)
    r = _run_cli("results", "ingest", "mix", "--file", str(results_path), env=env)
    assert r.returncode == 0, r.stderr

    out = tmp_path / "c1.csv"
    r = _run_cli("optimize", "--study", "mix", "--n", "3", "--seed", "0", "--out", str(out), env=env)
    assert r.returncode == 0, r.stderr

    iterations_path = home / "studies" / "mix" / "iterations.jsonl"
    iterations = [json.loads(line) for line in iterations_path.read_text().splitlines()]
    cv = iterations[0]["cv_r2"]
    assert cv["cost"] == 1.0  # exact by construction
    assert cv["yield"] > 0.5  # learnable smooth signal
