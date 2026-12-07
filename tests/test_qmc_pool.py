"""Tests for QMC (Sobol) sampling pools in formulab.candidates (Phase 4.5).

Contract:
    sample_feasible_points(spec, n, seed, method="uniform"|"sobol")

    * "uniform" is the existing behavior (default, backward compatible)
    * "sobol" uses a scrambled Sobol sequence for the free continuous
      predictors (low-discrepancy coverage of the box), balanced mapping for
      categorical levels, and keeps the existing Dirichlet rejection path for
      sum groups
    * deterministic per seed; different seeds give different pools

The pool probe showed acquisition quality improves monotonically with pool
size on medium-dimensional datasets (auto_mpg: 15.2% -> 11.6% gap going
4k -> 50k). QMC buys better coverage at a fixed pool size — cheaper than
brute-force pool growth.
"""

import numpy as np
import pytest

from formulab.candidates import generate_candidates, sample_feasible_points
from formulab.spec import CategoricalSpec, PredictorSpec, ResponseSpec, StudySpec, SumGroup


def _box_spec(d=4):
    return StudySpec(
        name="box",
        predictors=tuple(PredictorSpec(name=f"x{i}", min=0.0, max=1.0) for i in range(d)),
        responses=(ResponseSpec(name="y"),),
    )


def _mixed_spec():
    return StudySpec(
        name="mixed",
        predictors=(
            PredictorSpec(name="a", min=2.0, max=5.0),
            PredictorSpec(name="b", min=1.0, max=4.0),
            PredictorSpec(name="e", min=0.0, max=1.0),
            CategoricalSpec(name="c", levels=("lo", "mid", "hi"), ordered=False),
        ),
        responses=(ResponseSpec(name="y"),),
        sum_groups=(SumGroup(name="g", members=("a", "b"), cap=6.0),),
    )


def _quantile_deviation(values):
    """Mean |sorted value - uniform order-statistic quantile| per dimension."""
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    q = np.arange(1, n + 1) / (n + 1.0)
    return float(np.mean(np.abs(v - q)))


def test_sobol_pool_beats_uniform_on_stratification():
    spec = _box_spec(4)
    uni = sample_feasible_points(spec, n=1024, seed=0, method="uniform")
    sob = sample_feasible_points(spec, n=1024, seed=0, method="sobol")
    assert len(sob) == 1024
    uni_dev = max(_quantile_deviation([p[f"x{i}"] for p in uni]) for i in range(4))
    sob_dev = max(_quantile_deviation([p[f"x{i}"] for p in sob]) for i in range(4))
    assert sob_dev < uni_dev


def test_sobol_pool_feasible_with_sum_groups_and_categoricals():
    spec = _mixed_spec()
    pts = sample_feasible_points(spec, n=200, seed=3, method="sobol")
    assert len(pts) == 200
    levels = {"lo", "mid", "hi"}
    for p in pts:
        assert 2.0 - 1e-9 <= p["a"] <= 5.0 + 1e-9
        assert 1.0 - 1e-9 <= p["b"] <= 4.0 + 1e-9
        assert 0.0 - 1e-9 <= p["e"] <= 1.0 + 1e-9
        assert p["a"] + p["b"] <= 6.0 + 1e-9
        assert p["c"] in levels


def test_sobol_pool_covers_all_categorical_levels():
    spec = _mixed_spec()
    pts = sample_feasible_points(spec, n=300, seed=4, method="sobol")
    seen = {p["c"] for p in pts}
    assert seen == {"lo", "mid", "hi"}


def test_sobol_pool_deterministic_and_seed_sensitive():
    spec = _box_spec(3)
    a = sample_feasible_points(spec, n=64, seed=5, method="sobol")
    b = sample_feasible_points(spec, n=64, seed=5, method="sobol")
    c = sample_feasible_points(spec, n=64, seed=6, method="sobol")
    assert a == b
    assert a != c


def test_default_method_is_uniform():
    spec = _box_spec(2)
    assert sample_feasible_points(spec, n=50, seed=1) == sample_feasible_points(
        spec, n=50, seed=1, method="uniform"
    )


def test_generate_candidates_accepts_pool_method():
    """End-to-end: a sobol pool flows through generate_candidates."""
    from formulab.dataset import Dataset, Run
    from formulab.model import fit_response_models

    spec = _box_spec(2)
    spec = StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y"),),
    )
    rng = np.random.default_rng(7)
    ds = Dataset(spec)
    for i in range(20):
        a = float(rng.uniform(0.0, 10.0))
        b = float(rng.uniform(0.0, 10.0))
        y = float(-((a - 7.0) ** 2 + (b - 3.0) ** 2) + rng.normal(0.0, 1.0))
        ds.add_run(Run(f"r{i:03d}", {"a": a, "b": b}, {"y": y}))
    frame = ds.training_frame()
    models = fit_response_models(
        {"y": (frame[["a", "b"]].to_numpy(float), frame["y"].to_numpy(float))},
        random_state=0,
    )
    c1 = generate_candidates(spec, ds, models, n=3, seed=0, pool_method="sobol")
    c2 = generate_candidates(spec, ds, models, n=3, seed=0, pool_method="sobol")
    assert [c.values for c in c1] == [c.values for c in c2]
    for c in c1:
        assert 0.0 <= c.values["a"] <= 10.0
        assert 0.0 <= c.values["b"] <= 10.0
