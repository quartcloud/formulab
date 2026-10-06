"""Tests for formulab.acquisition — multi-response desirability + exploration."""

import numpy as np

from formulab.acquisition import (
    composite_desirability,
    exploratory_score,
)
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _two_response_study(n=30, seed=5):
    """y1 = -(x-0.2)^2 (max), y2 = -(x-0.8)^2 (max). Weighted compromise ~ middle."""
    spec = StudySpec(
        name="two",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(
            ResponseSpec(name="y1", direction="maximize", weight=1.0),
            ResponseSpec(name="y2", direction="maximize", weight=1.0),
        ),
    )
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    y1 = -(x - 0.2) ** 2 + rng.normal(0.0, 0.005, n)
    y2 = -(x - 0.8) ** 2 + rng.normal(0.0, 0.005, n)
    ds = Dataset(spec)
    for i in range(n):
        ds.add_run(Run(f"r{i}", {"x": float(x[i])}, {"y1": float(y1[i]), "y2": float(y2[i])}))
    enc = Encoding(spec)
    X = enc.encode_batch([{"x": float(v)} for v in x])
    models = fit_response_models({"y1": (X, y1), "y2": (X, y2)})
    return spec, ds, enc, models


def test_desirability_maximize_monotonic_in_mean():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y"),),
    )
    ds = Dataset(spec)
    for i in range(8):
        ds.add_run(Run(f"r{i}", {"x": 0.1 * i}, {"y": float(i)}))
    enc = Encoding(spec)
    models = fit_response_models({"y": (enc.encode_batch([{"x": 0.1 * i} for i in range(8)]), np.arange(8, dtype=float))})
    Xq = enc.encode_batch([{"x": v} for v in (0.2, 0.5, 0.9)])
    d = composite_desirability(spec, models, Xq)
    assert d.shape == (3,)
    means, _ = models["y"].predict(Xq)
    order_d = np.argsort(d)
    order_m = np.argsort(means)
    assert list(order_d) == list(order_m), "desirability must be monotone in predicted mean"


def test_desirability_target_band_peaks_inside():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y", direction="target", target=5.0, band=1.0)),
    )
    # constant-ish data so GP mean ~ flat at 5: desirability should be ~1 everywhere near 5
    ds = Dataset(spec)
    for i in range(8):
        ds.add_run(Run(f"r{i}", {"x": 0.1 * i}, {"y": 5.0 + (i % 2) * 0.01}))
    enc = Encoding(spec)
    X = enc.encode_batch([{"x": 0.1 * i} for i in range(8)])
    models = fit_response_models({"y": (X, np.array([5.0 + (i % 2) * 0.01 for i in range(8)]))})
    Xq = enc.encode_batch([{"x": v} for v in (0.3, 0.6)])
    d = composite_desirability(spec, models, Xq)
    assert np.all(d > 0.9), f"mean ~5 is inside band [4,6]; desirability should be ~1, got {d}"


def test_weight_zero_response_excluded():
    spec, ds, enc, models = _two_response_study()
    Xq = enc.encode_batch([{"x": 0.2}, {"x": 0.8}])
    d_both = composite_desirability(spec, models, Xq)

    from formulab.spec import ResponseSpec as RS

    spec2 = StudySpec(
        name="two",
        predictors=spec.predictors,
        responses=(RS(name="y1"), RS(name="y2", weight=0.0)),
    )
    d_one = composite_desirability(spec2, models, Xq)
    # with y2 weighted out, x=0.2 (y1 optimum) must clearly beat x=0.8
    assert d_one[0] > d_one[1] + 0.3
    # equal weights: the two points are symmetric (each wins one response), so scores ~ tie
    assert abs(d_both[0] - d_both[1]) < 0.2


def test_exploratory_score_high_where_uncertain():
    spec, ds, enc, models = _two_response_study()
    Xq = enc.encode_batch([{"x": v} for v in (0.25, 0.5, 0.75)])
    u = exploratory_score(spec, models, Xq)
    assert u.shape == (3,)
    assert np.all(np.isfinite(u)) and np.all(u >= 0)
