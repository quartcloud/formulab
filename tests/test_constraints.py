"""Tests for formulab.constraints - per-request hard constraint profiles."""

import numpy as np
import pytest

from formulab.constraints import ConstraintProfile, apply_constraints
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec, SumGroup


def _study():
    """Two predictors, one sum group (a+b <= 10), two responses."""
    spec = StudySpec(
        name="c",
        predictors=(
            PredictorSpec(name="a", min=0.0, max=10.0),
            PredictorSpec(name="b", min=0.0, max=10.0),
        ),
        responses=(ResponseSpec(name="y"), ResponseSpec(name="z")),
        sum_groups=(SumGroup(name="grp", members=("a", "b"), cap=10.0),),
    )
    ds = Dataset(spec)
    for i in range(6):
        a, b = float(i), float(2 + (i % 3))
        ds.add_run(Run(f"r{i:02d}", {"a": a, "b": b}, {"y": float(a), "z": 2.0}))
    enc = Encoding(spec)
    X = enc.encode_batch([r.values for r in ds.runs])
    data = {"y": (X, np.array([r.responses["y"] for r in ds.runs])),
            "z": (X, np.array([r.responses["z"] for r in ds.runs]))}
    models = fit_response_models(data)
    return spec, ds, enc, models


def test_profile_requires_name():
    with pytest.raises(ValueError, match="name"):
        ConstraintProfile()


def test_predictor_bounds_filter_pool():
    _spec, ds, _enc, _models = _study()
    pool = [dict(r.values) for r in ds.runs]
    prof = ConstraintProfile(name="tight", predictor_max={"a": 3.0})
    kept = apply_constraints(prof, pool)
    assert all(p["a"] <= 3.0 + 1e-9 for p in kept)
    assert len(kept) < len(pool)


def test_group_cap_filters_pool():
    spec, ds, _enc, _models = _study()
    pool = [dict(r.values) for r in ds.runs]
    prof = ConstraintProfile(name="cap", group_max={"grp": 6.0})
    kept = apply_constraints(prof, pool, spec=spec)
    assert all(p["a"] + p["b"] <= 6.0 + 1e-9 for p in kept)
    assert len(kept) < len(pool)


def test_unknown_predictor_name_rejected():
    spec, ds, _enc, _models = _study()
    prof = ConstraintProfile(name="bad", predictor_max={"nope": 1.0})
    with pytest.raises(ValueError, match="nope"):
        apply_constraints(prof, [dict(r.values) for r in ds.runs], spec=spec)


def test_response_floor_filters_by_prediction():
    spec, ds, enc, models = _study()
    pool = [dict(r.values) for r in ds.runs]  # y = a ranges 0..5
    Xp = enc.encode_batch(pool)
    pred_y = models['y'].predict(Xp)[0]
    prof = ConstraintProfile(name="floor", response_min={"y": 3.0})
    kept = apply_constraints(prof, pool, spec=spec, predictions={"y": pred_y})
    assert len(kept) < len(pool)
    # every kept point must have predicted y >= floor (within tolerance)
    for i, p in enumerate(pool):
        if p in kept:
            assert pred_y[i] >= 3.0 - 1e-6


def test_empty_pool_raises():
    spec, ds, _enc, _models = _study()
    prof = ConstraintProfile(name="impossible", predictor_max={"a": -1.0})
    with pytest.raises(ValueError, match="no feasible"):
        apply_constraints(prof, [dict(r.values) for r in ds.runs], spec=spec)


def test_no_constraints_is_identity():
    spec, ds, _enc, _models = _study()
    pool = [dict(r.values) for r in ds.runs]
    kept = apply_constraints(ConstraintProfile(name="none"), pool, spec=spec)
    assert len(kept) == len(pool)
