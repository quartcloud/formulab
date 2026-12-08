"""RED: multi-objective metrics — simulate must expose per-target cumulative
bests (RoundStat.cumulative_best_all) so the benchmark harness can report the
full picture for multi-target datasets, not just the primary response.

Also pins the harness contract: run_one rows carry mean_gap_pct_all (mean of
per-target final gap %), which equals final_gap_pct for single-target sets.
"""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from formulab.benchmarks import RoundStat, make_stress_study, simulate
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _load_harness():
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("formulab_run_benchmarks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _opt_names(spec):
    return [r.name for r in spec.responses if r.role == "optimize"]


def test_roundstat_carries_per_target_cumulative_bests():
    stress_spec, df = make_stress_study(n=120, d=4, m=3, seed=0)
    stats = simulate(stress_spec, df, n_init=20, rounds=3, seed=0)
    names = _opt_names(stress_spec)
    assert all(isinstance(s, RoundStat) for s in stats)
    for s in stats:
        assert set(s.cumulative_best_all) == set(names)
        # primary scalar stays consistent with the per-target dict
        primary = names[0]
        assert s.cumulative_best == s.cumulative_best_all[primary]


def test_per_target_bests_are_direction_monotone():
    # maximize responses: cumulative best per target is non-decreasing
    stress_spec, df = make_stress_study(n=120, d=4, m=3, seed=1)
    stats = simulate(stress_spec, df, n_init=20, rounds=4, seed=1)
    for name in _opt_names(stress_spec):
        vals = [s.cumulative_best_all[name] for s in stats]
        assert all(b >= a - 1e-12 for a, b in itertools.pairwise(vals))

    # minimize responses: cumulative best per target is non-increasing
    rng = np.random.default_rng(7)
    n, d, m = 120, 4, 3
    X = rng.uniform(0.0, 1.0, size=(n, d))
    predictors = tuple(PredictorSpec(name=f"x{i}", min=0.0, max=1.0) for i in range(d))
    responses = tuple(ResponseSpec(name=f"y{j}", direction="minimize") for j in range(m))
    Y = rng.normal(size=(n, m))
    df_min = pd.DataFrame(X, columns=[p.name for p in predictors])
    for j, r in enumerate(responses):
        df_min[r.name] = Y[:, j]
    min_spec = StudySpec(name="min_study", predictors=predictors, responses=responses)
    stats = simulate(min_spec, df_min, n_init=20, rounds=4, seed=2)
    for name in _opt_names(min_spec):
        vals = [s.cumulative_best_all[name] for s in stats]
        assert all(b <= a + 1e-12 for a, b in itertools.pairwise(vals))


def test_harness_reports_mean_gap_pct_all():
    harness = _load_harness()
    row = harness.run_one("edm", method="formulab", seed=0)
    assert "mean_gap_pct_all" in row
    assert isinstance(row["mean_gap_pct_all"], float)
    # single-target set: mean over one target == the primary gap metric
    row1 = harness.run_one("wine_red", method="formulab", seed=0)
    assert row1["mean_gap_pct_all"] == pytest.approx(row1["final_gap_pct"])
