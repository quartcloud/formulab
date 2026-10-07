"""Tests for formulab.acquisition — multi-response desirability + exploration."""

import numpy as np

from formulab.acquisition import (
    composite_desirability,
    desirability,
    exploratory_score,
)
from formulab.dataset import Dataset, Run
from formulab.encoding import Encoding
from formulab.model import fit_response_models
from formulab.spec import PredictorSpec, ResponseSpec, StudySpec


def _two_response_study(n=30, seed=5):
    """y1 = -(x-0.2)^2 (max), y2 = -(x-0.8)^2 (max). Equal-weight compromise ~ middle."""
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
    X = enc.encode_batch([{"x": 0.1 * i} for i in range(8)])
    models = fit_response_models({"y": (X, np.arange(8, dtype=float))})
    rspec = spec.responses[0]
    model = models["y"]
    Xq = enc.encode_batch([{"x": v} for v in (0.2, 0.5, 0.9)])
    means, _ = model.predict(Xq)
    d = desirability(rspec, model, means)
    assert list(np.argsort(d)) == list(np.argsort(means)), "desirability must be monotone in predicted mean"


def test_desirability_target_band_peaks_inside():
    spec = StudySpec(
        name="s",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y", direction="target", target=5.0, band=1.0),),
    )
    ds = Dataset(spec)
    for i in range(8):
        ds.add_run(Run(f"r{i}", {"x": 0.1 * i}, {"y": 5.0 + (i % 2) * 0.01}))
    enc = Encoding(spec)
    X = enc.encode_batch([{"x": 0.1 * i} for i in range(8)])
    models = fit_response_models({"y": (X, np.array([5.0 + (i % 2) * 0.01 for i in range(8)]))})
    rspec = spec.responses[0]
    model = models["y"]
    Xq = enc.encode_batch([{"x": v} for v in (0.3, 0.6)])
    means, _ = model.predict(Xq)
    d = desirability(rspec, model, means)
    assert np.all(d > 0.9), f"mean ~5 is inside band [4,6]; desirability should be ~1, got {d}"


def test_composite_desirability_weight_zero_response_excluded():
    spec, _, enc, models = _two_response_study()
    Xq = enc.encode_batch([{"x": 0.2}, {"x": 0.8}])

    # y2 weighted out: x=0.2 (y1 optimum) must clearly beat x=0.8
    d_one = composite_desirability(
        [spec.responses[0], ResponseSpec(name="y2", weight=0.0)], models, Xq
    )
    assert d_one[0] > d_one[1] + 0.3

    # equal weights: the two points are symmetric (each wins one response), so ~ tie
    d_both = composite_desirability(list(spec.responses), models, Xq)
    assert abs(d_both[0] - d_both[1]) < 0.2


def test_composite_desirability_prefers_compromise_region():
    spec, _, enc, models = _two_response_study()
    # y1 peaks at x=0.2, y2 at x=0.8: the midpoint should beat both extremes
    Xq = enc.encode_batch([{"x": v} for v in (0.2, 0.5, 0.8)])
    d = composite_desirability(list(spec.responses), models, Xq)
    assert int(np.argmax(d)) == 1, f"compromise x=0.5 should win, got {d}"


def _clustered_study():
    """Two dense clusters (x in [0.05, 0.4] and [0.6, 0.95]) with an empty gap at x~0.5."""
    spec = StudySpec(
        name="cl",
        predictors=(PredictorSpec(name="x", min=0.0, max=1.0),),
        responses=(ResponseSpec(name="y1"), ResponseSpec(name="y2")),
    )
    ds = Dataset(spec)
    for i in range(8):
        x = 0.05 + 0.35 * i / 7
        ds.add_run(Run(f"r{i:02d}", {"x": x}, {"y1": -((x - 0.2) ** 2) * 4 + 1, "y2": ((x - 0.8) ** 2) * (-4) + 1}))
    for i in range(8):
        x = 0.6 + 0.35 * i / 7
        ds.add_run(Run(f"r{8 + i:02d}", {"x": x}, {"y1": -((x - 0.2) ** 2) * 4 + 1, "y2": ((x - 0.8) ** 2) * (-4) + 1}))
    enc = Encoding(spec)
    X = enc.encode_batch([r.values for r in ds.runs])
    data = {
        "y1": (X, np.array([r.responses["y1"] for r in ds.runs])),
        "y2": (X, np.array([r.responses["y2"] for r in ds.runs])),
    }
    models = fit_response_models(data)
    return spec, ds, enc, models


def test_exploratory_score_high_where_uncertain():
    spec, ds, enc, models = _clustered_study()
    X_obs = enc.encode_batch([r.values for r in ds.runs])
    Xq = enc.encode_batch([{"x": v} for v in (0.25, 0.5, 0.75)])
    u = exploratory_score(list(spec.responses), models, Xq, X_obs_enc=X_obs)
    assert u.shape == (3,)
    assert np.all(np.isfinite(u)) and np.all(u >= 0)
    # data clusters at x<=0.4 and x>=0.6: the gap in the middle is where
    # both models are most uncertain -> exploratory score peaks there
    assert int(np.argmax(u)) == 1, f"expected peak uncertainty mid-gap, got {u}"


def test_exploratory_score_prefers_gap_over_empty_corner():
    spec, ds, enc, models = _clustered_study()
    X_obs = enc.encode_batch([r.values for r in ds.runs])
    # x=0.5 is the gap between clusters; x=1.0 is an empty corner beyond them.
    # Both are far from data, but the capped distance term keeps them comparable
    # and the GP-std term (higher mid-gap) must not be drowned by raw distance.
    Xq = enc.encode_batch([{"x": v} for v in (0.5, 1.0)])
    u = exploratory_score(list(spec.responses), models, Xq, X_obs_enc=X_obs)
    assert u[0] >= u[1], f"gap should beat empty corner: {u}"
