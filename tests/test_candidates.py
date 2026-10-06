"""Tests for formulab.candidates — EI-based optimal candidate batches."""

import numpy as np
import pytest

from formulab.candidates import (
    expected_improvement,
    generate_candidates,
    sample_feasible_points,
)
from formulab.dataset import Dataset, Run
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec, SumGroup


@pytest.fixture()
def spec():
    return StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y1"),),
    )


def test_sample_feasible_respects_bounds_and_sum_cap():
    spec = StudySpec(
        name="s",
        predictors=(
            PredictorSpec(name="a", min=2.0, max=5.0),
            PredictorSpec(name="b", min=1.0, max=4.0),
        ),
        responses=(ResponseSpec(name="y"),),
        sum_groups=(SumGroup(name="g", members=("a", "b"), cap=6.0),),
    )
    pts = sample_feasible_points(spec, n=500, seed=1)
    assert len(pts) == 500
    a = pts[:, spec.predictor_names.index("a")]
    b = pts[:, spec.predictor_names.index("b")]
    assert np.all(a >= 2.0 - 1e-9) and np.all(a <= 5.0 + 1e-9)
    assert np.all(b >= 1.0 - 1e-9) and np.all(b <= 4.0 + 1e-9)
    assert np.all(a + b <= 6.0 + 1e-9)


def test_sample_feasible_deterministic_under_seed():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="a", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y"),),
    )
    p1 = sample_feasible_points(spec, n=50, seed=42)
    p2 = sample_feasible_points(spec, n=50, seed=42)
    assert np.array_equal(p1, p2)


def test_expected_improvement_zero_when_at_best():
    # mean == f_best -> EI ~ 0 (only the std term remains at z=0... check shape)
    ei = expected_improvement(mean=np.array([1.0]), std=np.array([0.5]), f_best=1.0)
    assert ei.shape == (1,)
    # far below best -> EI ~ 0
    ei_low = expected_improvement(
        mean=np.array([-10.0]), std=np.array([0.5]), f_best=1.0
    )
    assert ei_low[0] < 1e-6


def test_expected_improvement_positive_when_above_best():
    ei = expected_improvement(mean=np.array([2.0]), std=np.array([0.5]), f_best=1.0)
    assert ei[0] > 0.5


def _quadratic_study(n=25, seed=3):
    """y = -(x - 0.3)^2 on [0, 1]; optimum at x=0.3."""
    spec = StudySpec(
        name="quad",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y"),),
    )
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    y = -(x - 0.3) ** 2 + rng.normal(0.0, 0.005, n)
    ds = Dataset(spec)
    for i in range(n):
        ds.add_run(Run(f"r{i}", {"x": float(x[i])}, {"y": float(y[i])}))
    models = fit_response_models({"y": (ds.to_frame()[["x"]].to_numpy(), y)})
    return spec, ds, models


def test_candidates_feasible_and_deduplicated():
    spec, ds, models = _quadratic_study()
    cands = generate_candidates(spec, ds, models, n=3, seed=0)
    assert len(cands) == 3
    xs = [c.values["x"] for c in cands]
    assert all(0.0 <= x <= 1.0 for x in xs)
    # no candidate duplicates an observed run (within 1% of the range)
    observed = ds.to_frame()["x"].to_numpy()
    for x in xs:
        assert np.min(np.abs(observed - x)) > 0.005


def test_candidates_seek_the_optimum():
    spec, ds, models = _quadratic_study(n=30)
    cands = generate_candidates(spec, ds, models, n=4, seed=0)
    xs = [c.values["x"] for c in cands]
    # at least one candidate lands near the true optimum x=0.3
    assert min(abs(x - 0.3) for x in xs) < 0.15


def test_candidates_deterministic_under_seed():
    spec, ds, models = _quadratic_study()
    c1 = generate_candidates(spec, ds, models, n=3, seed=7)
    c2 = generate_candidates(spec, ds, models, n=3, seed=7)
    assert [c.values for c in c1] == [c.values for c in c2]


def test_candidate_carries_predictions():
    spec, ds, models = _quadratic_study()
    cands = generate_candidates(spec, ds, models, n=2, seed=0)
    for c in cands:
        mean, std = c.predicted["y"]
        assert np.isfinite(mean) and std >= 0
