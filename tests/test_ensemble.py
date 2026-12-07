"""Phase 3 (M3) contracts: kernel-ensemble GP, RF second opinion, ensemble-aware scoring.

Ensemble combination formula (PRD M3 / docs/plans/2026-12-05-next-phases.md):
    mean  = sum_i w_i * mu_i
    std^2 = sum_i w_i * sigma_i^2  +  lambda * sum_i w_i * (mu_i - mean)^2
with weights normalized to sum 1 and lambda = lambda_disagreement >= 0.
Members are fitted on the SAME data, so the ensemble exposes ``.y`` (the shared
training target) and ``.member_stds()`` (one row per member) for the explore path.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.gaussian_process.kernels import RBF, Matern

from formulab.acquisition import exploratory_score
from formulab.model import (
    KERNEL_FAMILIES,
    EnsembleModel,
    RFModel,
    fit_ensemble_response_models,
    fit_response_models,
)
from formulab.spec import ResponseSpec


class StubModel:
    """Minimal surrogate stub with fixed (mean, std) predictions."""

    family = "stub"

    def __init__(self, y, mean: float = 0.0, std: float | list[float] = 1.0):
        self.y = np.asarray(y, float)
        self._mean = mean
        self._std = std

    def predict(self, Xq):
        n = np.asarray(Xq).shape[0]
        mean = np.asarray(self._mean, float) * np.ones(n)
        std = np.asarray(self._std, float) * np.ones(n)
        return mean, std

    def member_stds(self, Xq):
        n = np.asarray(Xq).shape[0]
        std = np.asarray(self._std, float) * np.ones(n)
        return std[None, :]

    def clone_for_cv(self, X, y):
        raise NotImplementedError("stub models cannot be refit")

    def cv_report(self):
        return {"r2": float("nan"), "n_folds": 0}


def _smooth_data(n=40, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 3))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1]
    return X, y


# --- combination formula -----------------------------------------------------


def test_ensemble_mean_is_weighted_average():
    a = StubModel(y=[0.0, 1.0], mean=1.0, std=0.0)
    b = StubModel(y=[0.0, 1.0], mean=3.0, std=0.0)
    ens = EnsembleModel([a, b], weights=[2.0, 1.0])
    Xq = np.zeros((4, 1))
    mean, std = ens.predict(Xq)
    # weights normalize to [2/3, 1/3] -> mean = 2/3*1 + 1/3*3 = 5/3
    assert np.allclose(mean, 5.0 / 3.0)
    # member stds are zero, but lambda=1 still inflates by disagreement:
    # 2/3*(1-5/3)^2 + 1/3*(3-5/3)^2 = 8/27 + 16/27 = 8/9
    assert np.allclose(std, np.sqrt(8.0 / 9.0))


def test_ensemble_std_squared_formula():
    a = StubModel(y=[0.0, 1.0], mean=1.0, std=1.0)
    b = StubModel(y=[0.0, 1.0], mean=3.0, std=2.0)
    Xq = np.zeros((3, 1))

    ens0 = EnsembleModel([a, b], lambda_disagreement=0.0)
    mean, std = ens0.predict(Xq)
    # lambda=0: std^2 = weighted mean of member variances = 0.5*1 + 0.5*4 = 2.5
    assert np.allclose(mean, 2.0)
    assert np.allclose(std, np.sqrt(2.5))

    ens1 = EnsembleModel([a, b], lambda_disagreement=1.0)
    _, std1 = ens1.predict(Xq)
    # + lambda * weighted variance of means:
    #   0.5*(1-2)^2 + 0.5*(3-2)^2 = 1.0  ->  std^2 = 3.5
    assert np.allclose(std1, np.sqrt(3.5))

    ens2 = EnsembleModel([a, b], lambda_disagreement=2.0)
    _, std2 = ens2.predict(Xq)
    assert np.allclose(std2, np.sqrt(2.5 + 2.0))


def test_ensemble_single_member_matches_member():
    a = StubModel(y=[0.0, 1.0], mean=2.0, std=3.0)
    ens = EnsembleModel([a], lambda_disagreement=5.0)
    mean, std = ens.predict(np.zeros((2, 1)))
    # single member: no disagreement variance possible; lambda term is zero
    assert np.allclose(mean, 2.0)
    assert np.allclose(std, 3.0)


def test_ensemble_rejects_invalid_config():
    a = StubModel(y=[0.0], std=1.0)
    with pytest.raises(ValueError):
        EnsembleModel([])  # empty ensemble
    with pytest.raises(ValueError):
        EnsembleModel([a, a], weights=[1.0])  # weights length mismatch
    with pytest.raises(ValueError):
        EnsembleModel([a, a], weights=[-1.0, 2.0])  # negative weight
    with pytest.raises(ValueError):
        EnsembleModel([a, a], weights=[0.0, 0.0])  # zero total weight
    with pytest.raises(ValueError):
        EnsembleModel([a, a], lambda_disagreement=-0.1)  # negative lambda


def test_ensemble_member_stds_stacks_members():
    members = [
        StubModel(y=[0.0, 1.0], std=1.0),
        StubModel(y=[0.0, 1.0], std=2.0),
        StubModel(y=[0.0, 1.0], std=3.0),
    ]
    ens = EnsembleModel(members)
    stds = ens.member_stds(np.zeros((5, 1)))
    assert stds.shape == (3, 5)
    assert np.allclose(stds[0], 1.0)
    assert np.allclose(stds[1], 2.0)
    assert np.allclose(stds[2], 3.0)


# --- kernel families ---------------------------------------------------------


def _walk(kernel):
    yield kernel
    for attr in ("k1", "k2"):
        sub = getattr(kernel, attr, None)
        if sub is not None:
            yield from _walk(sub)


def test_kernel_family_selection():
    data = {"y": _smooth_data()}
    m_rbf = fit_response_models(data, family="rbf", n_restarts_optimizer=0)["y"]
    assert any(isinstance(k, RBF) for k in _walk(m_rbf._gp.kernel_))

    m_m32 = fit_response_models(data, family="matern32", n_restarts_optimizer=0)["y"]
    assert any(isinstance(k, Matern) and k.nu == 1.5 for k in _walk(m_m32._gp.kernel_))

    m_default = fit_response_models(data, n_restarts_optimizer=0)["y"]
    assert any(isinstance(k, Matern) and k.nu == 2.5 for k in _walk(m_default._gp.kernel_))

    with pytest.raises(ValueError):
        fit_response_models(data, family="bogus")


def test_fit_ensemble_response_models_structure():
    data = {"y": _smooth_data(n=30), "z": _smooth_data(n=30, seed=4)}
    models = fit_ensemble_response_models(data, random_state=7)
    assert set(models) == {"y", "z"}
    for name in ("y", "z"):
        ens = models[name]
        assert isinstance(ens, EnsembleModel)
        assert [m.family for m in ens.members] == list(KERNEL_FAMILIES)
        Xq = np.full((5, 3), 0.5)
        mean, std = ens.predict(Xq)
        assert mean.shape == (5,) and std.shape == (5,)
        assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))
        assert np.all(std >= 0.0)


def test_ensemble_predictions_deterministic_under_seed():
    data = {"y": _smooth_data()}
    m1 = fit_ensemble_response_models(data, random_state=42)["y"]
    m2 = fit_ensemble_response_models(data, random_state=42)["y"]
    Xq = np.random.default_rng(0).uniform(size=(8, 3))
    a_mean, a_std = m1.predict(Xq)
    b_mean, b_std = m2.predict(Xq)
    assert np.array_equal(a_mean, b_mean)
    assert np.array_equal(a_std, b_std)


# --- random forest second opinion ----------------------------------------------


def test_rf_second_opinion_contract():
    data = {"y": _smooth_data()}
    X, y = data["y"]
    rf = RFModel("y", X, y, random_state=1)
    Xq = np.random.default_rng(2).uniform(size=(6, 3))
    mean, std = rf.predict(Xq)
    assert mean.shape == (6,) and std.shape == (6,)
    assert np.all(np.isfinite(mean))
    assert np.all(std >= 0.0)
    # the ensemble's .y contract: RF exposes the shared training target
    assert np.array_equal(np.asarray(rf.y), np.asarray(y))


def test_rf_uncertainty_grows_away_from_data():
    X = np.linspace(0.0, 1.0, 30)[:, None]
    y = np.sin(X[:, 0])
    rf = RFModel("y", X, y, random_state=3)
    _, std_inside = rf.predict(np.array([[0.5]]))
    _, std_outside = rf.predict(np.array([[5.0]]))
    assert std_outside[0] > std_inside[0]


def test_rf_deterministic_under_seed():
    data = {"y": _smooth_data()}
    X, y = data["y"]
    rf1 = RFModel("y", X, y, random_state=11)
    rf2 = RFModel("y", X, y, random_state=11)
    Xq = np.random.default_rng(5).uniform(size=(6, 3))
    m1, s1 = rf1.predict(Xq)
    m2, s2 = rf2.predict(Xq)
    assert np.array_equal(m1, m2)
    assert np.array_equal(s1, s2)


def test_ensemble_include_rf_has_four_members():
    data = {"y": _smooth_data()}
    models = fit_ensemble_response_models(data, include_rf=True, random_state=7)
    ens = models["y"]
    assert [m.family for m in ens.members] == [*KERNEL_FAMILIES, "rf"]
    assert isinstance(ens.members[-1], RFModel)
    mean, std = ens.predict(np.full((3, 3), 0.5))
    assert np.all(np.isfinite(mean)) and np.all(std >= 0.0)


# --- CV aggregation -----------------------------------------------------------


def test_ensemble_cv_report_on_learnable_signal():
    data = {"y": _smooth_data(n=40)}
    ens = fit_ensemble_response_models(data, random_state=7)["y"]
    report = ens.cv_report()
    assert report["n_folds"] == 5
    assert np.isfinite(report["r2"])
    assert report["r2"] > 0.0  # learnable smooth signal, like the GP baseline

    rf_ens = fit_ensemble_response_models(data, include_rf=True, random_state=7)["y"]
    rf_report = rf_ens.cv_report()
    assert rf_report["n_folds"] == 5
    assert np.isfinite(rf_report["r2"])


# --- explore path uses max-across-models -----------------------------------------


def test_exploratory_score_uses_max_across_members():
    responses = [ResponseSpec(name="y", direction="maximize")]
    # complementary uncertainty: per query point the max is [3, 5]
    a = StubModel(y=[0.0, 1.0], mean=0.0, std=[1.0, 5.0])
    b = StubModel(y=[0.0, 1.0], mean=0.0, std=[3.0, 1.0])
    ens = EnsembleModel([a, b])
    models = {"y": ens}
    Xq = np.zeros((2, 1))
    score = exploratory_score(responses, models, Xq)  # X_obs_enc=None -> std only
    # y scale = ptp([0,1]) = 1 -> score == max member std per point
    assert np.allclose(score, [3.0, 5.0])


def test_exploratory_score_gp_mode_unchanged():
    responses = [ResponseSpec(name="y", direction="maximize")]
    data = {"y": _smooth_data()}
    models = fit_response_models(data, n_restarts_optimizer=0)
    Xq = np.random.default_rng(1).uniform(size=(5, 3))
    score = exploratory_score(responses, models, Xq)
    _, std = models["y"].predict(Xq)
    scale = float(np.ptp(models["y"].y))
    assert np.allclose(score, std / scale)