"""Tests for hyperparameter warm-start across loop iterations (Phase 4.5).

Contract:
    * ResponseModel(..., theta0=np.ndarray | None): seed the kernel's initial
      theta. Wrong length -> silently falls back to the cold path (dimension
      guard); correct length -> the first optimization attempt starts there,
      so LML can never be worse than the cold fit (same restarts + warm point).
    * ResponseModel.theta property: the fitted kernel's theta (for persistence).
    * fit_response_models(..., theta0={name: array} | None): per-response.
    * store.last_theta(name) -> dict[str, list[float]] | None: theta map from
      the most recent iteration record that carries one (robust scan).
    * CLI `optimize --study` records "theta" in each iteration record;
      `--no-warm-start` disables reading it back.
    * benchmarks.simulate(..., pool_method=..., refine_top_k=..., warm_start=...)
      wires all three Phase 4.5 knobs for the acceptance harness.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from formulab import store
from formulab.model import ResponseModel, fit_response_models


def _data(n=30, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.sin(X[:, 0] * np.pi) + 0.1 * rng.standard_normal(n)
    return X, y


# --------------------------------------------------------------------------- #
# model level
# --------------------------------------------------------------------------- #


def test_theta0_wrong_length_falls_back_to_cold():
    X, y = _data()
    cold = ResponseModel("y", X, y, random_state=0)
    warm = ResponseModel("y", X, y, random_state=0, theta0=np.zeros(99))
    m1, s1 = cold.predict(X[:5])
    m2, s2 = warm.predict(X[:5])
    assert np.allclose(m1, m2) and np.allclose(s1, s2)


def test_theta_property_exposes_fitted_kernel_theta():
    X, y = _data()
    m = ResponseModel("y", X, y, random_state=0)
    theta = m.theta
    # kernel = ConstantKernel * Matern-ARD + WhiteKernel -> d + 2 theta entries
    assert theta.shape == (X.shape[1] + 2,)
    assert np.all(np.isfinite(theta))


def test_theta0_correct_length_never_worsens_lml():
    X, y = _data()
    cold = ResponseModel("y", X, y, random_state=0)
    theta_opt = cold.theta
    warm = ResponseModel("y", X, y, random_state=0, theta0=theta_opt)
    lml_cold = cold._gp.log_marginal_likelihood()
    lml_warm = warm._gp.log_marginal_likelihood()
    assert lml_warm >= lml_cold - 1e-6


def test_fit_response_models_accepts_theta0():
    X, y = _data()
    theta0 = {"y": np.zeros(X.shape[1])}
    models = fit_response_models({"y": (X, y)}, random_state=0, theta0=theta0)
    assert "y" in models
    models2 = fit_response_models({"y": (X, y)}, random_state=0, theta0=theta0)
    m1, _ = models["y"].predict(X[:3])
    m2, _ = models2["y"].predict(X[:3])
    assert np.allclose(m1, m2)


# --------------------------------------------------------------------------- #
# store level
# --------------------------------------------------------------------------- #


def test_store_last_theta_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path))
    from formulab.spec import PredictorSpec, ResponseSpec, StudySpec

    spec = StudySpec(
        name="w",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y"),),
    )
    store.create_study("w", spec)
    assert store.last_theta("w") is None

    store.append_iteration("w", {"iteration": 1, "seed": 0})
    assert store.last_theta("w") is None

    store.append_iteration("w", {"iteration": 2, "seed": 0, "theta": {"y": [0.5, -1.0]}})
    assert store.last_theta("w") == {"y": [0.5, -1.0]}

    # robust scan: a theta-less record after one with theta keeps the map
    store.append_iteration("w", {"iteration": 3, "seed": 0})
    assert store.last_theta("w") == {"y": [0.5, -1.0]}


# --------------------------------------------------------------------------- #
# CLI level (mirrors tests/test_store_cli.py harness)
# --------------------------------------------------------------------------- #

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
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )


def _initial_runs_csv(tmp_path, n=25, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = -((x - 0.3) ** 2) + rng.normal(0.0, 0.005, n)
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


def test_cli_optimize_records_theta_in_iteration(home):
    home = Path(home)
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)

    r = _run_cli(
        "optimize",
        "--study",
        "quad",
        "--n",
        "3",
        "--seed",
        "0",
        "--out",
        home / "c1.csv",
        home=home,
    )
    assert r.returncode == 0, r.stderr
    iters = _iterations(home)
    assert len(iters) == 1
    assert "theta" in iters[0]
    assert isinstance(iters[0]["theta"], dict)
    assert "y" in iters[0]["theta"]
    # quad spec: 1 continuous predictor -> kernel theta length = d + 2
    assert len(iters[0]["theta"]["y"]) == 3


def test_cli_warm_start_preserves_determinism_across_fresh_homes(home, tmp_path):
    """NFR-1: same data + same seed -> identical candidates, warm-start or not."""
    home = Path(home)
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    r = _run_cli(
        "optimize",
        "--study",
        "quad",
        "--n",
        "3",
        "--seed",
        "0",
        "--out",
        home / "c1.csv",
        home=home,
    )
    assert r.returncode == 0, r.stderr

    other = tmp_path / "home2"
    other.mkdir()
    _run_cli("study", "create", "quad", "--spec", _spec_file(other), home=other)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(other), home=other)
    r2 = _run_cli(
        "optimize",
        "--study",
        "quad",
        "--n",
        "3",
        "--seed",
        "0",
        "--out",
        other / "c1.csv",
        home=other,
    )
    assert r2.returncode == 0, r2.stderr
    assert (home / "c1.csv").read_text() == (other / "c1.csv").read_text()


def test_cli_no_warm_start_flag_accepted(home):
    home = Path(home)
    _run_cli("study", "create", "quad", "--spec", _spec_file(home), home=home)
    _run_cli("results", "ingest", "quad", "--file", _initial_runs_csv(home), home=home)
    r = _run_cli(
        "optimize",
        "--study",
        "quad",
        "--n",
        "3",
        "--seed",
        "0",
        "--out",
        home / "c1.csv",
        "--no-warm-start",
        home=home,
    )
    assert r.returncode == 0, r.stderr
    iters = _iterations(home)
    assert len(iters) == 1
    # theta is still recorded (audit value, FR-12) even when warm-start is off
    assert "theta" in iters[0]


# --------------------------------------------------------------------------- #
# benchmark harness level
# --------------------------------------------------------------------------- #


def test_simulate_accepts_phase45_knobs():
    from formulab import benchmarks as bench

    spec = bench.load_spec("wine_red")
    df = bench.load_data("wine_red")
    stats = bench.simulate(
        spec,
        df,
        seed=0,
        n_init=28,
        rounds=2,
        n_optimal=2,
        n_explore=0,
        pool_method="sobol",
        refine_top_k=2,
        warm_start=True,
    )
    assert len(stats) == 2
    assert all(s.cumulative_best is not None for s in stats)
