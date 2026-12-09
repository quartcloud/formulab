"""Per-response surrogate models: GP, kernel ensemble, random forest (M3)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from formulab.formula import SAFE_NAMES, compile_formula, eval_formula

#: Default optimizer restart budget for the main (non-CV) GP fit.
DEFAULT_N_RESTARTS_OPTIMIZER = 3

#: Kernel families available to the M3 ensemble (order = member order).
KERNEL_FAMILIES: tuple[str, ...] = ("matern52", "matern32", "rbf")


def _make_kernel(n_dims: int, isotropic: bool = False, family: str = "matern52"):
    # isotropic=True collapses the per-dimension lengthscales to one shared
    # value: a cheaper hyperparameter search when speed matters more than
    # per-predictor sensitivity (opt-in fast mode; ARD stays the default).
    length_scale = 1.0 if isotropic else np.ones(n_dims)
    bounds = (1e-2, 1e2)
    if family == "matern52":
        base = Matern(length_scale=length_scale, length_scale_bounds=bounds, nu=2.5)
    elif family == "matern32":
        base = Matern(length_scale=length_scale, length_scale_bounds=bounds, nu=1.5)
    elif family == "rbf":
        base = RBF(length_scale=length_scale, length_scale_bounds=bounds)
    else:
        raise ValueError(f"unknown kernel family {family!r} (expected one of {KERNEL_FAMILIES})")
    return ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(
        noise_level=1e-4, noise_level_bounds=(1e-8, 1e1)
    )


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
        family: str = "matern52",
        theta0: np.ndarray | None = None,
        _fitted_kernel=None,
    ):
        if len(X) != len(y):
            raise ValueError(f"response {name!r}: X and y length mismatch ({len(X)} vs {len(y)})")
        self.name = name
        self.family = family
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
        kernel = (
            _fitted_kernel
            if _fitted_kernel is not None
            else _make_kernel(self.X.shape[1], isotropic, family)
        )
        # Phase 4.5 warm-start: seed the kernel's initial theta from a previous
        # iteration's fitted hyperparameters. GPR's first optimization attempt
        # starts from kernel_.theta, so a correct-length seed can only improve
        # LML (same restarts + the warm point). Wrong length or non-finite ->
        # silently fall back to the cold path (dimension guard).
        if theta0 is not None and _fitted_kernel is None:
            t0 = np.asarray(theta0, dtype=float).ravel()
            if t0.shape == (len(kernel.theta),) and np.all(np.isfinite(t0)):
                kernel.theta = t0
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

    @property
    def theta(self) -> np.ndarray:
        """The fitted kernel's theta (hyperparameter vector) — for persistence.

        Length is structural: d for a bare kernel, d + 2 for the composite
        (ConstantKernel * Matern + WhiteKernel). Seed the next iteration with
        ``theta0=`` to warm-start the marginal-likelihood search.
        """
        return np.asarray(self._gp.kernel_.theta, dtype=float)

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean, std) at query points, in the original target scale."""
        Xs = np.asarray(Xq, dtype=float)
        if Xs.ndim == 1:
            Xs = Xs.reshape(-1, 1)
        mean_z, std_z = self._gp.predict(self._x_scaler.transform(Xs), return_std=True)
        mean = mean_z * self._y_std + self._y_mean
        std = np.abs(std_z) * self._y_std
        return mean, std

    def member_stds(self, Xq: np.ndarray) -> np.ndarray:
        """Per-member predictive std shaped (1, n_query) — a single-model ensemble."""
        _, std = self.predict(Xq)
        return np.asarray(std, dtype=float)[None, :]

    def clone_for_cv(self, X: np.ndarray, y: np.ndarray) -> ResponseModel:
        """Refit on a CV fold reusing this model's optimized kernel hyperparameters."""
        return ResponseModel(
            self.name,
            X,
            y,
            n_restarts_optimizer=0,
            random_state=self._random_state,
            _fitted_kernel=clone(self._gp.kernel_),
        )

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
            folds = min(n_folds, max(2, n // 5))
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


class RFModel:
    """Random forest second opinion for one response (M3).

    Uncertainty proxy: the std of the per-tree predictions at the query point.
    This is a *proxy*, not a calibrated posterior — tree spread grows away from
    the training data because the trees disagree there, which is exactly the
    signal the explore path wants.
    """

    def __init__(
        self,
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        n_estimators: int = 100,
        random_state: int | None = None,
    ):
        self.name = name
        self.family = "rf"
        self.X = np.asarray(X, dtype=float)
        if self.X.ndim == 1:
            self.X = self.X.reshape(-1, 1)
        self.y = np.asarray(y, dtype=float).ravel()
        if len(self.X) != len(self.y):
            raise ValueError(
                f"response {name!r}: X and y length mismatch ({len(self.X)} vs {len(self.y)})"
            )
        self._n_estimators = n_estimators
        self._random_state = random_state
        self._cv_cache: dict | None = None
        self._rf = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state).fit(
            self.X, self.y
        )

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean, std) across trees at query points, original target scale."""
        Xa = np.asarray(Xq, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        tree_preds = np.array([t.predict(Xa) for t in self._rf.estimators_])
        return tree_preds.mean(axis=0), tree_preds.std(axis=0)

    def member_stds(self, Xq: np.ndarray) -> np.ndarray:
        """Per-member predictive std shaped (1, n_query) — a single-model ensemble."""
        _, std = self.predict(Xq)
        return np.asarray(std, dtype=float)[None, :]

    def clone_for_cv(self, X: np.ndarray, y: np.ndarray) -> RFModel:
        return RFModel(
            self.name,
            X,
            y,
            n_estimators=self._n_estimators,
            random_state=self._random_state,
        )

    def cv_report(self, n_folds: int = 5) -> dict:
        """K-fold cross-validated R² on the original scale (cached)."""
        if self._cv_cache is not None:
            return self._cv_cache
        n = len(self.y)
        if n < 4:
            report = {"r2": float("nan"), "n_folds": 0}
        else:
            folds = min(n_folds, max(2, n // 5))
            kf = KFold(n_splits=folds, shuffle=True, random_state=0)
            r2s = []
            for tr, te in kf.split(self.X):
                sub = self.clone_for_cv(self.X[tr], self.y[tr])
                pred, _ = sub.predict(self.X[te])
                if np.ptp(self.y[te]) < 1e-12:
                    continue
                r2s.append(r2_score(self.y[te], pred))
            report = {"r2": float(np.mean(r2s)) if r2s else float("nan"), "n_folds": folds}
        self._cv_cache = report
        return report


class EnsembleModel:
    """Weighted ensemble of surrogate models fitted on the same data (M3).

    Combination:
        mean  = sum_i w_i * mu_i
        std^2 = sum_i w_i * sigma_i^2 + lambda * sum_i w_i * (mu_i - mean)^2

    The lambda term inflates uncertainty where members disagree: kernel families
    misspecified in different ways disagree exactly where the true surface is
    hard, and that disagreement is the signal the acquisition should see.
    Members must share the same training data (the ensemble exposes ``.y``).
    """

    def __init__(self, members, weights=None, lambda_disagreement: float = 1.0):
        members = list(members)
        if not members:
            raise ValueError("ensemble requires at least one member")
        if lambda_disagreement < 0:
            raise ValueError(f"lambda_disagreement must be >= 0 (got {lambda_disagreement})")
        if weights is None:
            w = np.full(len(members), 1.0 / len(members))
        else:
            w = np.asarray(weights, dtype=float)
            if w.size != len(members):
                raise ValueError(f"weights length {w.size} does not match {len(members)} members")
            if np.any(w < 0):
                raise ValueError("ensemble weights must be non-negative")
            if w.sum() <= 0:
                raise ValueError("ensemble weights must sum to a positive value")
            w = w / w.sum()
        self.members = members
        self.weights = w
        self.lambda_disagreement = float(lambda_disagreement)
        self.family = "ensemble"
        self._cv_cache: dict | None = None

    @property
    def y(self) -> np.ndarray:
        """Shared training target (all members are fitted on the same data)."""
        return self.members[0].y

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Combined (mean, std) at query points, original target scale."""
        Xa = np.asarray(Xq, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        n = Xa.shape[0]
        means = np.empty((len(self.members), n))
        stds = np.empty((len(self.members), n))
        for i, m in enumerate(self.members):
            mu, sd = m.predict(Xa)
            means[i] = mu
            stds[i] = sd
        w = self.weights[:, None]
        mean = (w * means).sum(axis=0)
        var = (w * stds**2).sum(axis=0) + self.lambda_disagreement * (w * (means - mean) ** 2).sum(
            axis=0
        )
        return mean, np.sqrt(np.maximum(var, 0.0))

    def member_stds(self, Xq: np.ndarray) -> np.ndarray:
        """Per-member predictive std shaped (n_members, n_query).

        The explore path takes the max across these rows: chase regions where
        *any* member is uncertain. The combined (disagreement-inflated) std
        drives the optimal EI path instead.
        """
        Xa = np.asarray(Xq, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        rows = []
        for m in self.members:
            arr = np.asarray(m.member_stds(Xa), dtype=float)
            rows.append(arr.reshape(1, -1) if arr.ndim == 1 else arr)
        return np.vstack(rows)

    def clone_for_cv(self, X: np.ndarray, y: np.ndarray):
        raise NotImplementedError(
            "ensembles are not CV-fold models; use cv_report() which refits members"
        )

    def cv_report(self, n_folds: int = 5) -> dict:
        """K-fold cross-validated R² of the *combined* ensemble prediction.

        Each fold refits every member on the training portion (GPs reuse their
        optimized kernel; RF refits), combines, and scores the held-out portion.
        """
        if self._cv_cache is not None:
            return self._cv_cache
        ref = self.members[0]
        X, y = ref.X, ref.y
        n = len(y)
        if n < 4:
            report = {"r2": float("nan"), "n_folds": 0}
        else:
            folds = min(n_folds, max(2, n // 5))
            kf = KFold(n_splits=folds, shuffle=True, random_state=0)
            r2s = []
            for tr, te in kf.split(X):
                fold_models = [m.clone_for_cv(X[tr], y[tr]) for m in self.members]
                ens = EnsembleModel(
                    fold_models,
                    weights=self.weights,
                    lambda_disagreement=self.lambda_disagreement,
                )
                pred, _ = ens.predict(X[te])
                if np.ptp(y[te]) < 1e-12:
                    continue
                r2s.append(r2_score(y[te], pred))
            report = {"r2": float(np.mean(r2s)) if r2s else float("nan"), "n_folds": folds}
        self._cv_cache = report
        return report


class FormulaModel:
    """Exact surrogate for a computed (formula) response.

    Duck-types the surrogate contract (``.y``, ``.predict(Xq) -> (mean, std)``,
    ``.member_stds(Xq)``, ``.cv_report()``, ``.family``) without fitting
    anything: the formula *is* the model, so predictions are exact by
    construction and predictive std is identically zero.  ``predictor_names``
    gives the column order of ``X``; the formula binds by name, so its
    variable order need not match the column order.
    """

    def __init__(self, name: str, X: np.ndarray, formula: str, predictor_names: list[str]):
        self.name = name
        self.family = "formula"
        self._names = list(predictor_names)
        self._code = compile_formula(formula, set(self._names) | set(SAFE_NAMES))
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        self.X = Xa
        self.y = self._evaluate(Xa)

    def _evaluate(self, Xa: np.ndarray) -> np.ndarray:
        columns = {name: Xa[:, i] for i, name in enumerate(self._names)}
        return np.asarray(eval_formula(self._code, columns), dtype=float).ravel()

    def predict(self, Xq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean, std) at query points — mean is exact, std is identically zero."""
        Xa = np.asarray(Xq, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        mean = self._evaluate(Xa)
        return mean, np.zeros_like(mean)

    def member_stds(self, Xq: np.ndarray) -> np.ndarray:
        """Per-member predictive std shaped (1, n_query) — always zero."""
        _, std = self.predict(Xq)
        return np.asarray(std, dtype=float)[None, :]

    def cv_report(self, n_folds: int = 5) -> dict:
        """Exact by construction: R² = 1.0, no CV folds needed."""
        return {"r2": 1.0, "n_folds": 0}


#: Any surrogate the acquisition/candidate layers accept. Duck-typed contract:
#: ``.y``, ``.predict(Xq) -> (mean, std)``, ``.member_stds(Xq)``,
#: ``.cv_report()``, ``.family``.
SurrogateModel = ResponseModel | RFModel | EnsembleModel | FormulaModel


def fit_response_models(
    data: Mapping[str, tuple[np.ndarray | list, np.ndarray | list]],
    n_restarts_optimizer: int = DEFAULT_N_RESTARTS_OPTIMIZER,
    random_state: int | None = None,
    n_jobs: int = 1,
    isotropic: bool = False,
    family: str = "matern52",
    theta0: Mapping[str, np.ndarray] | None = None,
) -> dict[str, ResponseModel]:
    """Fit one GP per response. ``data`` maps name -> (X, y).

    ``n_jobs`` > 1 fits responses in parallel via joblib; results are
    numerically identical to serial fitting when ``random_state`` is fixed,
    since each response's GP is independent and seeded explicitly.
    ``isotropic=True`` shares one length scale across all predictors (faster
    hyperparameter search, less per-predictor sensitivity) — opt-in fast mode.
    ``family`` selects the kernel family (see ``KERNEL_FAMILIES``).
    ``theta0`` maps response name -> previous fitted theta; entries with the
    wrong length are ignored per-response (dimension guard).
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
            name,
            Xa,
            ya,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
            isotropic=isotropic,
            family=family,
            theta0=theta0.get(name) if theta0 else None,
        )

    if n_jobs == 1:
        results = [_fit_one(name, X, y) for name, (X, y) in items]
    else:
        results = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(name, X, y) for name, (X, y) in items)
    return dict(results)


def fit_ensemble_response_models(
    data: Mapping[str, tuple[np.ndarray | list, np.ndarray | list]],
    families: tuple[str, ...] | list[str] = KERNEL_FAMILIES,
    weights=None,
    lambda_disagreement: float = 1.0,
    include_rf: bool = False,
    random_state: int | None = None,
    n_jobs: int = 1,
    isotropic: bool = False,
) -> dict[str, EnsembleModel]:
    """Fit one kernel-ensemble surrogate per response (M3).

    Members are one GP per kernel family (default: Matérn-5/2, Matérn-3/2, RBF),
    all fitted on the same data; ``include_rf=True`` appends a random-forest
    second opinion. ``weights`` (optional) reweights members; ``lambda_disagreement``
    scales the disagreement-inflation term of the combined std.
    """
    per_family = [
        fit_response_models(
            data,
            family=f,
            random_state=random_state,
            n_jobs=n_jobs,
            isotropic=isotropic,
        )
        for f in families
    ]
    rf_models: dict[str, RFModel] = {}
    if include_rf:
        for name, (X, y) in data.items():
            rf_models[name] = RFModel(
                name,
                np.asarray(X, dtype=float),
                np.asarray(y, dtype=float).ravel(),
                random_state=random_state,
            )
    result: dict[str, EnsembleModel] = {}
    for name in data:
        members: list[SurrogateModel] = [pf[name] for pf in per_family]
        if include_rf:
            members.append(rf_models[name])
        result[name] = EnsembleModel(
            members, weights=weights, lambda_disagreement=lambda_disagreement
        )
    return result
