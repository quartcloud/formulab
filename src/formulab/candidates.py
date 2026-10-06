"""Optimal candidate generation via expected improvement over feasible samples."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from formulab.dataset import Dataset
from formulab.model import ResponseModel
from formulab.spec import StudySpec


@dataclass(frozen=True)
class Candidate:
    run_id: str
    values: dict[str, float]  # predictor name -> value (feasible)
    predicted: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (mean, std)
    score: float = 0.0
    kind: str = "optimal"


def expected_improvement(
    mean: np.ndarray, std: np.ndarray, f_best: float
) -> np.ndarray:
    """EI for maximization of a GP with given predictive mean/std."""
    std = np.maximum(std, 1e-9)
    z = (mean - f_best) / std
    return mean - f_best + std * (norm.pdf(z) + z * norm.cdf(z))


def sample_feasible_points(spec: StudySpec, n: int, seed: int) -> np.ndarray:
    """Sample ``n`` points satisfying box bounds and bounded-sum groups.

    Predictors in a sum group are drawn by splitting a random total S ~ U(0, cap)
    with Dirichlet(1) proportions; predictors outside any group are uniform on
    their bounds. Rejection sampling enforces per-predictor bounds inside groups.
    """
    names = spec.predictor_names
    idx = {name: i for i, name in enumerate(names)}
    lo = np.array([spec.predictor(nm).min for nm in names])
    hi = np.array([spec.predictor(nm).max for nm in names])

    groups = [tuple(idx[m] for m in g.members) for g in spec.sum_groups]
    grouped: set[int] = {i for g in groups for i in g}
    free = [i for i in range(len(names)) if i not in grouped]

    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    attempts = 0
    max_attempts = n * 200 + 10_000
    while len(pts) < n and attempts < max_attempts:
        attempts += 1
        p = np.empty(len(names))
        for i in free:
            p[i] = rng.uniform(lo[i], hi[i])
        ok = True
        for g, cap in zip(groups, [g.cap for g in spec.sum_groups]):
            total = rng.uniform(0.0, cap)
            props = rng.dirichlet(np.ones(len(g)))
            vals = total * props
            if any(vals[j] < lo[g[j]] - 1e-9 or vals[j] > hi[g[j]] + 1e-9 for j in range(len(g))):
                ok = False
                break
            for j, gi in enumerate(g):
                p[gi] = vals[j]
        if ok:
            pts.append(p)
    if len(pts) < n:
        raise RuntimeError(
            f"could not sample {n} feasible points (bounds/sum groups too tight?)"
        )
    return np.array(pts[:n])


def generate_candidates(
    spec: StudySpec,
    dataset: Dataset,
    models: dict[str, ResponseModel],
    n: int = 3,
    seed: int = 0,
    target: str | None = None,
    n_samples: int = 4000,
) -> list[Candidate]:
    """Generate ``n`` optimal candidates for one objective response.

    Greedy Kriging-believer selection over a feasible sample pool: each pick
    maximizes EI against the best of (observed values + previously picked
    predicted means), which spreads picks across promising regions.
    """
    if target is None:
        optimize = [r.name for r in spec.responses if r.role == "optimize"]
        if not optimize:
            raise ValueError("study has no responses with role='optimize'")
        target = optimize[0]
    model = models[target]

    train = dataset.training_frame()
    X_obs = train[list(spec.predictor_names)].to_numpy(dtype=float)
    y_obs = train[target].dropna().to_numpy(dtype=float)
    f_best = float(np.max(y_obs)) if len(y_obs) else 0.0

    pool = sample_feasible_points(spec, n_samples, seed=seed)
    means, stds = model.predict(pool)

    # Exclude points too close to observed runs (standardized space).
    ranges = np.ptp(X_obs, axis=0) if len(X_obs) else 1.0
    ranges = np.where(ranges < 1e-12, 1.0, ranges)
    Xs_obs = (X_obs - X_obs.mean(axis=0)) / ranges
    if len(X_obs):
        diff = ((pool - X_obs.mean(axis=0)) / ranges)[:, None, :] - Xs_obs[None, :, :]
        dists = np.linalg.norm(diff, axis=2).min(axis=1)
    else:
        dists = np.full(len(pool), np.inf)

    used = np.zeros(len(pool), dtype=bool)

    # Adaptive minimum distance to observed runs (standardized space): a fraction
    # of the median nearest-neighbor spacing between observations. Halve until
    # some eligible points remain, so dense data never forces duplicates.
    min_dist = 0.0
    if len(X_obs) > 1:
        obs_dists = np.linalg.norm(
            Xs_obs[:, None, :] - Xs_obs[None, :, :], axis=2
        )
        np.fill_diagonal(obs_dists, np.inf)
        nn = float(np.median(obs_dists.min(axis=1)))
        for frac in (0.25, 0.1, 0.025):
            candidate = frac * nn
            if ((dists > candidate) & ~used).any():
                min_dist = candidate
                break

    candidates: list[Candidate] = []
    for i in range(n):
        ei = expected_improvement(means, stds, f_best)
        eligible = ~used & (dists > min_dist if len(X_obs) else True)
        if not eligible.any():  # pool exhausted near data; relax distance filter
            eligible = ~used
        scores = np.where(eligible, ei, -np.inf)
        j = int(np.argmax(scores))
        used[j] = True

        values = {name: float(pool[j, k]) for k, name in enumerate(spec.predictor_names)}
        predicted = {}
        for rname, m in models.items():
            pm, ps = m.predict(pool[j : j + 1])
            predicted[rname] = (float(pm[0]), float(ps[0]))
        candidates.append(
            Candidate(
                run_id=f"c{i + 1:03d}",
                values=values,
                predicted=predicted,
                score=float(ei[j]),
                kind="optimal",
            )
        )
        f_best = max(f_best, float(means[j]))
    return candidates
