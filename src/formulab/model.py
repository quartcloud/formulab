"""Per-response Gaussian process surrogate models."""

from __future__ import annotations

import math

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


class ResponseModel:
    """Gaussian process for one response, fitted on standardized inputs/targets.

    Predictions are returned in the original (unstandardized) scale.
    """

    def __init__(self, name: str, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError(
                f"response {name!r}: X and y length mismatch ({len(X)} vs {len(y)})"
            )
        self.name = name
        self.X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.X.ndim == 1:
            self.X = self.X.reshape(-1, 1)
        self.y = np.asarray(y, dtype=float).ravel()

        self._x_scaler = StandardScaler().fit(self.X)
        y_std = float(self.y.std())
        self._y_mean = float(self.y.mean())
        self._y_std = y_std if y_std > 0 else 1.0

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(self.X.shape[1]),
            length_scale_bounds=(1e-2, 1e2),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e1))
        self._gp = GaussianProcessRegressor(
            kernel=kernel, alpha=0.0, normalize_y=False, n_restarts_optimizer=3
        ).fit(self._x_scaler.transform(self.X), (self.y - self._y_mean) / self._y_std)
        self._cv_cache: dict | None = None

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) at query points, in the original target scale."""
        Xs = np.atleast_2d(np.asarray(Xq, dtype=float))
        if Xs.ndim == 1:
            Xs = Xs.reshape(-1, 1)
        mean_z, std_z = self._gp.predict(self._x_scaler.transform(Xs), return_std=True)
        mean = mean_z * self._y_std + self._y_mean
        std = np.abs(std_z) * self._y_std
        return mean, std

    def cv_report(self, n_folds: int = 5) -> dict:
        """K-fold cross-validated R² on the original scale (cached)."""
        if self._cv_cache is not None:
            return self._cv_cache
        n = len(self.y)
        if n < 4:
            report = {"r2": float("nan"), "n_folds": 0}
        else:
            folds = min(n_folds, n // 5 or 2)
            kf = KFold(n_splits=folds, shuffle=True, random_state=0)
            r2s = []
            for tr, te in kf.split(self.X):
                sub = ResponseModel(
                    self.name, self.X[tr], self.y[tr]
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
) -> dict[str, ResponseModel]:
    """Fit one GP per response. ``data`` maps name -> (X, y)."""
    models: dict[str, ResponseModel] = {}
    for name, (X, y) in data.items():
        Xa, ya = np.asarray(X, dtype=float), np.asarray(y, dtype=float).ravel()
        if len(Xa) != len(ya):
            raise ValueError(
                f"response {name!r}: X and y length mismatch ({len(Xa)} vs {len(ya)})"
            )
        models[name] = ResponseModel(name, Xa, ya)
    return models
