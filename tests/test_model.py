"""Tests for formulab.model — per-response Gaussian process surrogate."""

import numpy as np
import pytest

from formulab.model import ResponseModel, fit_response_models


def _make_data(n=40, seed=7):
    """Smooth 1-D function with noise: f(x) = sin(2x) + 0.5x on [0, 1]."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 1.0, n))
    y = np.sin(2 * x) + 0.5 * x + rng.normal(0.0, 0.02, n)
    return x, y


def test_fit_and_predict_close_to_observed_points():
    x, y = _make_data()
    model = fit_response_models({"y1": (x, y)})["y1"]

    mean, std = model.predict(x[:5])
    assert np.allclose(mean, y[:5], atol=0.1)  # interpolates near data
    assert np.all(std < 0.05)  # low uncertainty at observed points


def test_predict_returns_mean_and_std_arrays():
    x, y = _make_data()
    model = fit_response_models({"y1": (x, y)})["y1"]

    Xq = np.array([[0.3], [0.7]])
    mean, std = model.predict(Xq)
    assert mean.shape == (2,)
    assert std.shape == (2,)
    assert np.all(std >= 0)


def test_uncertainty_grows_away_from_data():
    x, y = _make_data()
    # data only in [0.4, 1.0]
    mask = x > 0.4
    model = fit_response_models({"y1": (x[mask], y[mask])})["y1"]

    _, std_near = model.predict(np.array([[0.5]]))
    _, std_far = model.predict(np.array([[0.05]]))
    assert std_far[0] > std_near[0]


def test_predictions_in_original_scale():
    x, y = _make_data()
    # rescale targets by 100x: predictions must come back on that scale
    model = fit_response_models({"y1": (x, y * 100)})["y1"]
    mean, _ = model.predict(x[:3])
    assert np.allclose(mean, y[:3] * 100, atol=5.0)  # ~2% of the target range


def test_fit_reports_cv_score_per_response():
    x, y = _make_data(n=60)
    models = fit_response_models({"y1": (x, y)})
    report = models["y1"].cv_report()
    assert "r2" in report
    assert report["r2"] > 0.5  # smooth function, low noise


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length"):
        fit_response_models({"y1": (np.array([0.0, 0.5]), np.array([1.0]))})
