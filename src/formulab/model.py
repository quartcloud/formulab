"""Per-response Gaussian process surrogate models."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

#: Default optimizer restart budget for the main (non-CV) GP fit.
DEFAULT_N_RESTARTS_OPTIMIZER = 3


def _make_kernel(n_dims: int, isotropic: bool = False):
    # isotropic=True collapses the per-dimension lengthscales to one shared
    # value: a cheaper hyperparameter search when speed matters more than
    # per-predictor sensitivity (opt-in fast mode; ARD stays the default).
    length_scale = 1.0 if isotropic else np.ones(n_dims)
    return ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=length_scale,
        length_scale_bounds=(1e-2, 1e2),
        nu=2.5,
    ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e1))


class ResponseModel:
    """Gaussian process for one response, fitted on standardized inputs/targets.

    Predictions are returned in the original (unstandardized) scale.
    """

    def __init__(
        self,
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        n_restarts_optimizer: int = DEFAULT_N_RESTARTS_OPTIMIZER,
        random_state: int | None = None,
        isotropic: bool = False,
        _fitted_kernel=None,
    ):
        if len(X) != len(y):
            raise ValueError(
                f"response {name!r}: X and y length mismatch ({len(X)} vs {len(y)})"
            )
        self.name = name
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        self.X = Xa
        self.y = np.asarray(y, dtype=float).ravel()
        self._n_restarts_optimizer = n_restarts_optimizer
        self._random_state = random_state

        self._x_scaler = StandardScaler().fit(self.X)
        y_std = float(self.y.std())
        self._y_mean = float(self.y.mean())
        self._y_std = y_std if y_std > 0 else 1.0

        # _fitted_kernel lets cv_report() reuse already-optimized hyperparameters
        # instead of re-running the expensive marginal-likelihood search per fold.
        kernel = _fitted_kernel if _fitted_kernel is not None else _make_kernel(self.X.shape[1], isotropic)
        optimizer = "fmin_l_bfgs_b" if _fitted_kernel is None else None
        self._gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=0.0,
            normalize_y=False,
            n_restarts_optimizer=n_restarts_optimizer,
            optimizer=optimizer,
            random_state=random_state,
        ).fit(self._x_scaler.transform(self.X), (self.y - self._y_mean) / self._y_std)
        self._cv_cache: dict | None = None

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) at query points, in the original target scale."""
        Xs = np.asarray(Xq, dtype=float)
        if Xs.ndim == 1:
            Xs = Xs.reshape(-1, 1)
        mean_z, std_z = self._gp.predict(self._x_scaler.transform(Xs), return_std=True)
        mean = mean_z * self._y_std + self._y_mean
        std = np.abs(std_z) * self._y_std
        return mean, std

    def cv_report(self, n_folds: int = 5) -> dict:
        """K-fold cross-validated R² on the original scale (cached).

        Fold models reuse this model's already-optimized kernel hyperparameters
        (clone + refit with optimizer=None) instead of re-running the expensive
        marginal-likelihood search per fold — this is the dominant NFR-2 cost
        when it isn't short-circuited.
        """
        if self._cv_cache is not None:
            return self._cv_cache
        n = len(self.y)
        if n < 4:
            report = {"r2": float("nan"), "n_folds": 0}
        else:
            folds = min(n_folds, n // 5 or 2)
            kf = KFold(n_splits=folds, shuffle=True, random_state=0)
            fitted_kernel = clone(self._gp.kernel_)
            r2s = []
            for tr, te in kf.split(self.X):
                sub = ResponseModel(
                    self.name,
                    self.X[tr],
                    self.y[tr],
                    n_restarts_optimizer=0,
                    random_state=self._random_state,
                    _fitted_kernel=fitted_kernel,
                )
                pred, _ = sub.predict(self.X[te])
                if np.ptp(self.y[te]) < 1e-12:
                    continue
                r2s.append(r2_score(self.y[te], pred))
            report = {"r2": float(np.mean(r2s)) if r2s else float("nan"), "n_folds": folds}
        self._cv_cache = report
        return report


def fit_response_models(
    data: dict[str, tuple[np.ndarray | list, np.ndarray | list]],
    n_restarts_optimizer: int = DEFAULT_N_RESTARTS_OPTIMIZER,
    random_state: int | None = None,
    n_jobs: int = 1,
    isotropic: bool = False,
) -> dict[str, ResponseModel]:
    """Fit one GP per response. ``data`` maps name -> (X, y).

    ``n_jobs`` > 1 fits responses in parallel via joblib; results are
    numerically identical to serial fitting when ``random_state`` is fixed,
    since each response's GP is independent and seeded explicitly.
    ``isotropic=True`` shares one length scale across all predictors (faster
    hyperparameter search, less per-predictor sensitivity) — opt-in fast mode.
    """
    items = list(data.items())
    for name, (X, y) in items:
        if len(np.asarray(X)) != len(np.asarray(y)):
            raise ValueError(
                f"response {name!r}: X and y length mismatch "
                f"({len(np.asarray(X))} vs {len(np.asarray(y))})"
            )

    def _fit_one(name, X, y):
        Xa, ya = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
        return name, ResponseModel(
            name, Xa, ya,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
            isotropic=isotropic,
        )

    if n_jobs == 1:
        results = [_fit_one(name, X, y) for name, (X, y) in items]
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_fit_one)(name, X, y) for name, (X, y) in items
        )
    return dict(results)
