"""Benchmark-harness tests for the persisted study loop (Phase 4 acceptance).

``formulab.benchmarks.study_loop`` drives the real CLI (in-process) through
create -> ingest -> optimize -> ingest rounds, so the harness exercises the
same persistence path a user would, at benchmark scale.
"""

import numpy as np
import pandas as pd
import pytest

from formulab import benchmarks as bench
from formulab import store
from formulab.spec import spec_from_dict


SPEC_DICT = {
    "name": "quad",
    "predictors": [{"name": "x", "min": 0.0, "max": 1.0}],
    "responses": [{"name": "y"}],
}


def _quad_data(n=60, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = -(x - 0.3) ** 2 + rng.normal(0.0, 0.005, n)
    return pd.DataFrame({"x": x, "y": y})


def test_study_loop_logs_iterations_and_learns(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    spec = spec_from_dict(SPEC_DICT)
    result = bench.study_loop(spec, _quad_data(), "loop", seed=0,
                              n_init=25, rounds=5, n_optimal=3, n_explore=1)
    assert result.n_iterations == 5
    ys = [r["y"] for r in result.trajectory]
    # maximize direction: best observed must be monotone non-decreasing
    assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))
    # the loop actually learns: true optimum is y=0 at x=0.3
    assert result.final_best > -0.1
    assert result.wall_s > 0.0


def test_study_loop_stability_flag_on_flat_objective(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    spec = spec_from_dict(SPEC_DICT)
    df = pd.DataFrame({"x": np.linspace(0.0, 1.0, 60), "y": np.full(60, 5.0)})
    result = bench.study_loop(spec, df, "flat", seed=0,
                              n_init=25, rounds=5, n_optimal=3, n_explore=0,
                              patience=3)
    assert result.n_iterations == 5
    # best observed never changes on a flat surface -> stability fires
    assert result.stable is True
    assert result.stable_for >= 3


def test_study_loop_is_seed_deterministic(tmp_path, monkeypatch):
    spec = spec_from_dict(SPEC_DICT)
    df = _quad_data()
    trajectories = []
    for i in range(2):
        monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / f"home{i}"))
        result = bench.study_loop(spec, df, "loop", seed=42,
                                  n_init=25, rounds=3, n_optimal=3, n_explore=0)
        trajectories.append([r["y"] for r in result.trajectory])
    assert trajectories[0] == trajectories[1]


CAT_SPEC_DICT = {
    "name": "catdemo",
    "predictors": [
        {"name": "x", "min": 0.0, "max": 1.0},
        {"name": "orientation", "levels": ["2", "3", "4", "5"]},
    ],
    "responses": [{"name": "y"}],
}


def test_study_loop_handles_numeric_string_categorical_levels(tmp_path, monkeypatch):
    # Regression (caught by the energy_efficiency acceptance run): pandas
    # re-infers numeric-string categorical columns as int when study_loop
    # reads the candidates CSV back; levels must stay strings.
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    spec = spec_from_dict(CAT_SPEC_DICT)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "x": rng.uniform(0.0, 1.0, 40),
        "orientation": rng.choice(["2", "3", "4", "5"], 40),
        "y": rng.normal(0.0, 1.0, 40),
    })
    result = bench.study_loop(spec, df, "catloop", seed=0,
                              n_init=20, rounds=2, n_optimal=2, n_explore=0)
    assert result.n_iterations == 2


def test_study_loop_rerun_overwrites_previous(tmp_path, monkeypatch):
    monkeypatch.setenv("FORMULAB_HOME", str(tmp_path / "home"))
    spec = spec_from_dict(SPEC_DICT)
    df = _quad_data()
    first = bench.study_loop(spec, df, "loop", seed=0, n_init=25, rounds=3,
                             n_optimal=3, n_explore=0)
    # a second run with the same study name must not fail on "already exists"
    second = bench.study_loop(spec, df, "loop", seed=0, n_init=25, rounds=3,
                              n_optimal=3, n_explore=0)
    assert second.n_iterations == first.n_iterations == 3
    assert [r["y"] for r in second.trajectory] == [r["y"] for r in first.trajectory]