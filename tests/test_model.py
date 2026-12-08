"""Tests for formulab.model — per-response Gaussian process surrogate."""

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import Matern

from formulab.model import EnsembleModel, ResponseModel, RFModel, fit_response_models


def _find_matern(kernel):
    """Walk a composite sklearn kernel tree to its Matern component."""
    if isinstance(kernel, Matern):
        return kernel
    for attr in ("k1", "k2"):
        sub = getattr(kernel, attr, None)
        if sub is not None:
            found = _find_matern(sub)
            if found is not None:
                return found
    return None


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


def test_response_model_accepts_optimizer_budget_and_random_state():
    """NFR-2 knobs: optimizer restart budget + deterministic fits."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(40, 3))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=40)
    model = ResponseModel("y", X, y, n_restarts_optimizer=0, random_state=0)
    mean, std = model.predict(np.array([[0.5, 0.5, 0.5]]))
    assert mean.shape == (1,)
    assert np.all(std >= 0)


def test_parallel_fits_match_serial_with_fixed_random_state():
    """joblib-parallel fits must equal serial fits when seeds are pinned."""
    rng = np.random.default_rng(7)
    X = rng.uniform(size=(40, 4))
    data = {
        f"y{j}": (X, np.sin(X[:, 0] + j) + 0.1 * rng.normal(size=40))
        for j in range(4)
    }
    serial = fit_response_models(data, random_state=0)
    parallel = fit_response_models(data, random_state=0, n_jobs=2)
    Xq = rng.uniform(size=(6, 4))
    for name in data:
        mean_s, _ = serial[name].predict(Xq)
        mean_p, _ = parallel[name].predict(Xq)
        np.testing.assert_allclose(mean_p, mean_s, rtol=1e-10, atol=1e-10)


def test_cv_report_tracks_learnable_signal_with_cheap_folds():
    """CV R² stays informative on learnable data even with cheap fold fits."""
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(60, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rng.normal(size=60)
    model = fit_response_models({"y": (X, y)}, n_restarts_optimizer=0)["y"]
    report = model.cv_report()
    assert report["r2"] > 0.8


def test_isotropic_kernel_mode_shares_single_length_scale():
    """Opt-in fast mode collapses per-dimension lengthscales to one shared value."""
    rng = np.random.default_rng(11)
    X = rng.uniform(size=(30, 5))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=30)
    data = {"y": (X, y)}

    iso = fit_response_models(data, isotropic=True)["y"]
    aniso = fit_response_models(data)["y"]

    iso_ls = np.asarray(_find_matern(iso._gp.kernel_).length_scale)
    aniso_ls = np.asarray(_find_matern(aniso._gp.kernel_).length_scale)
    assert iso_ls.size == 1  # one shared length scale across all 5 dims
    assert aniso_ls.size == 5  # default stays anisotropic ARD


def test_cv_report_survives_tiny_training_sets():
    """Regression: with 5-9 training runs the fold count collapsed to 1
    (``n // 5 or 2`` -> 1, since 1 is truthy) and KFold(n_splits=1) raised.
    A brand-new study's first runs must still cross-validate."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(6, 2))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rng.normal(size=6)
    gp = ResponseModel("y", X, y, n_restarts_optimizer=0, random_state=0)
    rf = RFModel("y", X, y, random_state=0)
    ens = EnsembleModel([gp, rf])
    for model in (gp, rf, ens):
        assert model.cv_report()["n_folds"] >= 2
