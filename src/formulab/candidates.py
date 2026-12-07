"""Optimal candidate generation via expected improvement over feasible samples."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

from formulab.constraints import ConstraintProfile
from formulab.dataset import Dataset
from formulab.encoding import Encoding
from formulab.model import SurrogateModel
from formulab.spec import PredictorSpec, StudySpec


@dataclass(frozen=True)
class Candidate:
    run_id: str
    values: dict[str, float | str]  # predictor name -> value (feasible; str for categoricals)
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


def sample_feasible_points(spec: StudySpec, n: int, seed: int) -> list[dict[str, float | str]]:
    """Sample ``n`` feasible rows as dicts.

    Continuous predictors in a sum group are drawn by splitting a random total
    S ~ U(0, cap) with Dirichlet(1) proportions; free continuous predictors are
    uniform on their bounds; categorical predictors draw uniformly from levels.
    Rejection sampling enforces per-predictor bounds inside groups.
    """
    cont = spec.continuous_names
    idx = {name: i for i, name in enumerate(cont)}
    lo = np.array([spec.predictor(nm).min for nm in cont])
    hi = np.array([spec.predictor(nm).max for nm in cont])

    groups = [tuple(idx[m] for m in g.members) for g in spec.sum_groups]
    grouped: set[int] = {i for g in groups for i in g}
    free = [i for i in range(len(cont)) if i not in grouped]
    cats = [(name, tuple(spec.predictor(name).levels)) for name in spec.categorical_names]

    rng = np.random.default_rng(seed)
    pts: list[dict[str, float | str]] = []
    attempts = 0
    max_attempts = n * 200 + 10_000
    while len(pts) < n and attempts < max_attempts:
        attempts += 1
        p: dict[str, float | str] = {}
        for i in free:
            p[cont[i]] = float(rng.uniform(lo[i], hi[i]))
        ok = True
        for g, cap in zip(groups, [g.cap for g in spec.sum_groups]):
            total = rng.uniform(0.0, cap)
            props = rng.dirichlet(np.ones(len(g)))
            vals = total * props
            if any(vals[j] < lo[g[j]] - 1e-9 or vals[j] > hi[g[j]] + 1e-9 for j in range(len(g))):
                ok = False
                break
            for j, gi in enumerate(g):
                p[cont[gi]] = float(vals[j])
        if not ok:
            continue
        for name, levels in cats:
            p[name] = str(rng.choice(levels))
        pts.append(p)
    if len(pts) < n:
        raise RuntimeError(
            f"could not sample {n} feasible points (bounds/sum groups too tight?)"
        )
    return pts


def round_to_increments(
    spec: StudySpec, row: dict[str, float | str], increments: dict[str, float]
) -> dict[str, float | str]:
    """Snap continuous predictors to practical lab increments.

    Values are rounded to the nearest grid point and clamped to bounds; if a
    sum group then exceeds its cap, members are stepped down one increment at
    a time (most headroom first) until feasible. Categoricals pass through.
    """
    out = dict(row)
    for name, inc in increments.items():
        p = spec.predictor(name)
        if not isinstance(p, PredictorSpec):
            continue
        v = round(float(out[name]) / inc) * inc
        out[name] = float(round(min(max(v, p.min), p.max), 9))

    for g in spec.sum_groups:
        while sum(float(out[m]) for m in g.members) > g.cap + 1e-9:
            best, best_room = None, -1.0
            for m in g.members:
                inc = increments.get(m)
                if inc is None:
                    continue
                room = float(out[m]) - spec.predictor(m).min
                if room >= inc - 1e-9 and room > best_room:
                    best, best_room = m, room
            if best is None:
                raise ValueError(
                    f"sum group {g.name!r} cannot be repaired to cap {g.cap} "
                    f"with the given increments (row={out})"
                )
            out[best] = float(round(float(out[best]) - increments[best], 9))
    return out


def generate_candidates(
    spec: StudySpec,
    dataset: Dataset,
    models: Mapping[str, SurrogateModel],
    n: int = 3,
    seed: int = 0,
    target: str | None = None,
    n_samples: int = 4000,
    encoding: Encoding | None = None,
    n_explore: int = 0,
    rounding_increments: dict[str, float] | None = None,
    profile: ConstraintProfile | None = None,
    run_id_prefix: str = "",
) -> list[Candidate]:
    """Generate ``n`` optimal + ``n_explore`` exploratory candidates.

    Optimal picks maximize the acquisition score over a feasible sample pool:
      - single objective (explicit ``target``, or exactly one optimize-role
        response): M1 behavior — greedy Kriging-believer EI against the best of
        observed values and previously picked predicted means;
      - multiple objectives: weighted composite desirability over predicted
        means (linear normalization for maximize/minimize, band desirability
        for target responses) — ranks regions by trade-off quality;

    Exploratory picks maximize normalized predictive uncertainty (UCB) so they
    widen the search into regions where any objective's model is unsure. Dedup
    and distance filters operate in encoded standardized space, so categorical
    level changes count as real movement.
    ``rounding_increments`` snaps continuous predictors to practical lab
    increments (with sum-group repair); all scoring and predictions then use
    the rounded, bench-realizable points.
    """
    if encoding is None:
        encoding = Encoding(spec)
    # Lazy import: acquisition re-exports expected_improvement from this module,
    # so a top-level import here would be circular.
    from formulab.acquisition import composite_desirability, exploratory_score

    optimize_responses = [r for r in spec.responses if r.role == "optimize"]
    if not optimize_responses:
        raise ValueError("study has no responses with role='optimize'")
    # The M1 greedy-EI path maximizes; route minimize/target single-objective
    # studies through the direction-aware composite-desirability path instead.
    single_objective = (
        target is None
        and len(optimize_responses) == 1
        and optimize_responses[0].direction == "maximize"
    )
    if target is None:
        target = optimize_responses[0].name

    train = dataset.training_frame()
    keep_any = train[list(models)].notna().any(axis=1)
    obs_rows = train.loc[keep_any, spec.predictor_names].to_dict("records")

    pool_rows = sample_feasible_points(spec, n_samples, seed=seed)
    if rounding_increments:
        # snap to lab increments; exact duplicates collapse (grid collisions)
        pool_rows = [round_to_increments(spec, r, rounding_increments) for r in pool_rows]
        seen: set[tuple[float | str, ...]] = set()
        deduped: list[dict[str, float | str]] = []
        for r in pool_rows:
            key = tuple(r[k] for k in spec.predictor_names)
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        pool_rows = deduped
        if len(pool_rows) < n + n_explore:
            raise ValueError(
                f"rounding increments leave only {len(pool_rows)} distinct feasible points, "
                f"fewer than the requested {n} optimal + {n_explore} exploratory candidates"
            )

    if profile is not None:
        from formulab.constraints import apply_constraints

        preds: dict[str, np.ndarray] = {}
        for rname, m in models.items():
            pm, _ = m.predict(encoding.encode_batch(pool_rows))
            preds[rname] = pm
        pool_rows = apply_constraints(profile, pool_rows, spec=spec, predictions=preds)

    X_pool = encoding.encode_batch(pool_rows)
    X_obs_enc = encoding.encode_batch(obs_rows)

    # Exclude points too close to observed runs (encoded standardized space).
    ranges = np.ptp(X_obs_enc, axis=0) if len(X_obs_enc) else 1.0
    ranges = np.where(ranges < 1e-12, 1.0, ranges)
    Xs_obs = (X_obs_enc - X_obs_enc.mean(axis=0)) / ranges
    if len(X_obs_enc):
        diff = ((X_pool - X_obs_enc.mean(axis=0)) / ranges)[:, None, :] - Xs_obs[None, :, :]
        dists = np.linalg.norm(diff, axis=2).min(axis=1)
    else:
        dists = np.full(len(pool_rows), np.inf)

    used = np.zeros(len(pool_rows), dtype=bool)

    # Adaptive minimum distance to observed runs (standardized space): a fraction
    # of the median nearest-neighbor spacing between observations. Halve until
    # some eligible points remain, so dense data never forces duplicates.
    min_dist = 0.0
    if len(X_obs_enc) > 1:
        obs_dists = np.linalg.norm(
            Xs_obs[:, None, :] - Xs_obs[None, :, :], axis=2
        )
        np.fill_diagonal(obs_dists, np.inf)
        nn = float(np.median(obs_dists.min(axis=1)))
        for frac in (1.0, 0.5, 0.25):
            candidate = frac * nn
            if ((dists > candidate) & ~used).any():
                min_dist = candidate
                break

    def _predict_all(j: int) -> dict[str, tuple[float, float]]:
        predicted = {}
        for rname, m in models.items():
            pm, ps = m.predict(X_pool[j : j + 1])
            predicted[rname] = (float(pm[0]), float(ps[0]))
        return predicted

    def _pick(scores: np.ndarray) -> int | None:
        eligible = ~used & (dists > min_dist if len(X_obs_enc) else True)
        if not eligible.any():  # pool exhausted near data; relax distance filter
            eligible = ~used
        s = np.where(eligible, scores, -np.inf)
        return int(np.argmax(s))

    candidates: list[Candidate] = []

    if single_objective:
        # M1 behavior: greedy Kriging-believer EI against the best of observed
        # values and previously picked predicted means. Direction-aware: for a
        # minimize response we maximize the negated objective (min y == max -y).
        model = models[target]
        sign = -1.0 if spec.response(target).direction == "minimize" else 1.0
        keep_t = train[target].notna()
        y_obs = train.loc[keep_t, target].to_numpy(dtype=float)
        f_best = float(np.max(sign * y_obs)) if len(y_obs) else 0.0
        means, stds = model.predict(X_pool)
        for i in range(n):
            ei = expected_improvement(sign * means, stds, f_best)
            j = _pick(ei)
            used[j] = True
            candidates.append(
                Candidate(
                    run_id=f"{run_id_prefix}c{i + 1:03d}",
                    values=dict(pool_rows[j]),
                    predicted=_predict_all(j),
                    score=float(ei[j]),
                    kind="optimal",
                )
            )
            f_best = max(f_best, float(sign * means[j]))
    else:
        # Multi-objective: weighted composite desirability (predicted trade-off
        # quality per response, incl. target bands), with a neighborhood mask
        # so picks spread across regions instead of stacking on one point.
        Xs_pool = (X_pool - X_obs_enc.mean(axis=0)) / ranges if len(X_obs_enc) else None
        scores = composite_desirability(optimize_responses, models, X_pool)
        for i in range(n):
            j = _pick(scores)
            used[j] = True
            if Xs_pool is not None and min_dist > 0:
                d = np.linalg.norm(Xs_pool - Xs_pool[j], axis=1)
                used |= d < min_dist
            candidates.append(
                Candidate(
                    run_id=f"{run_id_prefix}c{i + 1:03d}",
                    values=dict(pool_rows[j]),
                    predicted=_predict_all(j),
                    score=float(scores[j]),
                    kind="optimal",
                )
            )

    if n_explore > 0:
        # Exploratory picks chase normalized predictive uncertainty (UCB) and
        # stay at least min_dist away from every previously picked candidate.
        Xs_pool = (X_pool - X_obs_enc.mean(axis=0)) / ranges if len(X_obs_enc) else None
        u = exploratory_score(optimize_responses, models, X_pool, X_obs_enc=X_obs_enc)
        for i in range(n_explore):
            eligible = ~used & (dists > min_dist if len(X_obs_enc) else True)
            if not eligible.any():
                eligible = ~used
            s = np.where(eligible, u, -np.inf)
            j = int(np.argmax(s))
            used[j] = True
            if Xs_pool is not None and min_dist > 0:
                d = np.linalg.norm(Xs_pool - Xs_pool[j], axis=1)
                used |= d < min_dist
            candidates.append(
                Candidate(
                    run_id=f"{run_id_prefix}e{i + 1:03d}",
                    values=dict(pool_rows[j]),
                    predicted=_predict_all(j),
                    score=float(u[j]),
                    kind="explore",
                )
            )
    return candidates
