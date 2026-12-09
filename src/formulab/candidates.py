"""Optimal candidate generation via expected improvement over feasible samples."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm, qmc

from formulab.cardinality import row_cardinality_ok, sample_active_sets
from formulab.constraints import ConstraintProfile
from formulab.dataset import Dataset
from formulab.encoding import Encoding
from formulab.model import SurrogateModel
from formulab.spec import CardinalityGroup, CategoricalSpec, PredictorSpec, StudySpec


@dataclass(frozen=True)
class Candidate:
    run_id: str
    values: dict[str, float | str]  # predictor name -> value (feasible; str for categoricals)
    predicted: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (mean, std)
    score: float = 0.0
    kind: str = "optimal"


def expected_improvement(mean: np.ndarray, std: np.ndarray, f_best: float) -> np.ndarray:
    """EI for maximization of a GP with given predictive mean/std."""
    std = np.maximum(std, 1e-9)
    z = (mean - f_best) / std
    return mean - f_best + std * (norm.pdf(z) + z * norm.cdf(z))


def sample_feasible_points(
    spec: StudySpec,
    n: int,
    seed: int,
    method: str = "uniform",
    groups: tuple[CardinalityGroup, ...] | None = None,
) -> list[dict[str, float | str]]:
    """Sample ``n`` feasible rows as dicts.

    Continuous predictors in a sum group are drawn by splitting a random total
    S ~ U(0, cap) with Dirichlet(1) proportions; free continuous predictors are
    uniform on their bounds; categorical predictors draw uniformly from levels.
    Rejection sampling enforces per-predictor bounds inside groups.

    ``method="sobol"`` swaps the uniform draw for free continuous predictors to
    a scrambled Sobol sequence (low-discrepancy coverage of the box); sum groups
    keep the Dirichlet rejection path and categorical levels are assigned
    round-robin (exactly balanced coverage). Deterministic per seed.

    ``groups`` selects the cardinality groups enforced on the pool: ``None``
    (default) enforces ``spec.effective_cardinality_groups`` (the user groups
    plus the implicit sparsity-budget group); an explicit tuple enforces exactly
    those groups instead (``()`` disables enforcement entirely). Active-set
    masks come from :func:`sample_active_sets`; inactive continuous predictors
    are parked at their off-value and inactive categorical predictors at their
    off level.
    """
    if method not in ("uniform", "sobol"):
        raise ValueError(f"unknown sampling method {method!r} (expected 'uniform' or 'sobol')")
    eff = tuple(spec.effective_cardinality_groups) if groups is None else tuple(groups)
    if eff:
        return _sample_cardinality_constrained(spec, n, seed, method, eff)
    if method == "sobol":
        return _sample_sobol(spec, n, seed)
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
        raise RuntimeError(f"could not sample {n} feasible points (bounds/sum groups too tight?)")
    return pts


def _sample_sobol(spec: StudySpec, n: int, seed: int) -> list[dict[str, float | str]]:
    """QMC pool: scrambled Sobol coverage for free continuous predictors.

    Free continuous dims come from a scrambled Sobol sequence drawn to the next
    power of two (Sobol balance requires 2^k points), sliced to ``n`` — the
    prefix keeps the low-discrepancy coverage without the balance warning.
    Sum groups keep the uniform pool's Dirichlet rejection path (the group
    simplex is low-dimensional and rejection is cheap there); categorical
    levels are assigned round-robin so coverage is exactly balanced.
    """
    if n <= 0:
        return []
    cont = spec.continuous_names
    idx = {name: i for i, name in enumerate(cont)}
    lo = np.array([spec.predictor(nm).min for nm in cont])
    hi = np.array([spec.predictor(nm).max for nm in cont])
    groups = [tuple(idx[m] for m in g.members) for g in spec.sum_groups]
    grouped: set[int] = {i for g in groups for i in g}
    free = [i for i in range(len(cont)) if i not in grouped]
    cats = [(name, tuple(spec.predictor(name).levels)) for name in spec.categorical_names]

    rng = np.random.default_rng(seed)
    d_free = len(free)
    if d_free:
        k = 0
        while (1 << k) < n:
            k += 1
        U = qmc.Sobol(d_free, scramble=True, seed=seed).random_base2(k)[:n]
    else:
        U = np.zeros((n, 0))

    # Sum-group values: Dirichlet rejection, same path as the uniform pool.
    # Decoupled from the Sobol rows: free dims are always feasible (affine map
    # of [0,1) onto the bounds), so rejection only ever concerns group members.
    group_vals: list[dict[str, float]] = []
    attempts = 0
    max_attempts = n * 200 + 10_000
    while len(group_vals) < n and attempts < max_attempts:
        attempts += 1
        row_vals: dict[str, float] = {}
        ok = True
        for g, cap in zip(groups, [gg.cap for gg in spec.sum_groups]):
            total = rng.uniform(0.0, cap)
            props = rng.dirichlet(np.ones(len(g)))
            vals = total * props
            if any(vals[j] < lo[g[j]] - 1e-9 or vals[j] > hi[g[j]] + 1e-9 for j in range(len(g))):
                ok = False
                break
            for j, gi in enumerate(g):
                row_vals[cont[gi]] = float(vals[j])
        if ok:
            group_vals.append(row_vals)
    if len(group_vals) < n:
        raise RuntimeError(f"could not sample {n} feasible points (bounds/sum groups too tight?)")

    pts: list[dict[str, float | str]] = []
    for i in range(n):
        p: dict[str, float | str] = {}
        for jj, ci in enumerate(free):
            p[cont[ci]] = float(lo[ci] + U[i, jj] * (hi[ci] - lo[ci]))
        p.update(group_vals[i])
        for name, levels in cats:
            p[name] = str(levels[i % len(levels)])
        pts.append(p)
    return pts


def _sample_cardinality_constrained(
    spec: StudySpec,
    n: int,
    seed: int,
    method: str,
    groups: tuple[CardinalityGroup, ...],
) -> list[dict[str, float | str]]:
    """Pool rows whose active sets satisfy the given cardinality groups.

    Each row's active-set mask comes from :func:`sample_active_sets`. Inactive
    continuous predictors are parked at their off-value (default: min) and
    inactive categorical predictors at their off level (default: first level).
    Active free continuous predictors draw uniformly (``method="uniform"``) or
    from a scrambled Sobol sequence (``method="sobol"``); active categorical
    predictors draw from their non-off levels (round-robin under sobol). Active
    sum-group members follow the same Dirichlet rejection path as the
    unconstrained sampler; parked members sit at their off-values.
    """
    if n <= 0:
        return []
    pnames = list(spec.predictor_names)
    idx = {nm: i for i, nm in enumerate(pnames)}
    d = len(pnames)
    rng = np.random.default_rng(seed)
    forced_zero = frozenset(
        i
        for i, p in enumerate(spec.predictors)
        if isinstance(p, CategoricalSpec) and len(p.levels) == 1
    )
    gidx = [(tuple(idx[m] for m in g.members), g.min_active, g.max_active) for g in groups]
    z_list = sample_active_sets(gidx, d, rng, n, forced_zero)

    # Per-coordinate metadata: bounds, off-values, non-off categorical levels.
    lo = np.zeros(d)
    hi = np.zeros(d)
    off_cont: dict[str, float] = {}
    off_level: dict[str, str] = {}
    non_off: dict[str, tuple[str, ...]] = {}
    is_cat = [False] * d
    for jj, nm in enumerate(pnames):
        ps = spec.predictor(nm)
        if isinstance(ps, CategoricalSpec):
            is_cat[jj] = True
            off = ps.off_value if ps.off_value is not None else ps.levels[0]
            off_level[nm] = off
            non_off[nm] = tuple(l for l in ps.levels if l != off)
        else:
            off_cont[nm] = ps.off_value if ps.off_value is not None else ps.min
            lo[jj] = ps.min
            hi[jj] = ps.max

    # Free continuous coords (not in a sum group) carry the Sobol columns when
    # method="sobol"; sum-group members keep the Dirichlet rejection path.
    grouped = [False] * d
    for g in spec.sum_groups:
        for m in g.members:
            grouped[idx[m]] = True
    free_coords = [jj for jj in range(d) if not is_cat[jj] and not grouped[jj]]
    U = None
    if method == "sobol" and free_coords:
        k = 0
        while (1 << k) < n:
            k += 1
        U = qmc.Sobol(len(free_coords), scramble=True, seed=seed).random_base2(k)[:n]

    # Sum-group member coordinates (coordinate-indexed; bounds come from lo/hi).
    sg = [(g, [idx[m] for m in g.members]) for g in spec.sum_groups]

    pts: list[dict[str, float | str]] = []
    for i in range(n):
        z = z_list[i]
        p: dict[str, float | str] = {}
        for fi, jj in enumerate(free_coords):
            nm = pnames[jj]
            if z[jj]:
                if U is not None:
                    p[nm] = float(lo[jj] + U[i, fi] * (hi[jj] - lo[jj]))
                else:
                    p[nm] = float(rng.uniform(lo[jj], hi[jj]))
            else:
                p[nm] = float(off_cont[nm])
        for g, g_idx in sg:
            active = [j for j in g_idx if z[j]]
            inactive = [j for j in g_idx if not z[j]]
            # Parked members consume their off-values from the cap, so active
            # members split only the remaining room — never the full cap.
            parked_off = sum(off_cont[pnames[j]] for j in inactive)
            if parked_off > g.cap + 1e-9:
                raise RuntimeError(
                    f"sum group {g.name!r}: parked off-values sum to {parked_off}, "
                    f"exceeding cap {g.cap} (cardinality constraints plus off-values "
                    f"make this sum group infeasible)"
                )
            room = max(g.cap - parked_off, 0.0)
            if not active:
                for j in inactive:
                    p[pnames[j]] = float(off_cont[pnames[j]])
                continue
            vals = None
            for _ in range(200):
                total = rng.uniform(0.0, room)
                props = rng.dirichlet(np.ones(len(active)))
                cand = total * props
                if all(lo[j] - 1e-9 <= c <= hi[j] + 1e-9 for j, c in zip(active, cand)):
                    vals = cand
                    break
            if vals is None:
                raise RuntimeError(
                    f"could not sample sum group {g.name!r} within predictor bounds"
                )
            for j, c in zip(active, vals):
                p[pnames[j]] = float(c)
            for j in inactive:
                p[pnames[j]] = float(off_cont[pnames[j]])
        for jj in range(d):
            if not is_cat[jj]:
                continue
            nm = pnames[jj]
            if z[jj]:
                no = non_off[nm]
                if method == "sobol":
                    p[nm] = str(no[i % len(no)])
                else:
                    p[nm] = str(rng.choice(no))
            else:
                p[nm] = str(off_level[nm])
        pts.append(p)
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
    pool_method: str = "uniform",
    refine_top_k: int = 0,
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
    ``pool_method`` selects the pool sampler ("uniform" or "sobol");
    ``refine_top_k`` L-BFGS-B polishes the top-scoring optimal candidates in
    unit-box space (the pool remains the global explorer; refinement never
    lowers a recorded score).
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

    def _snap_dedupe(rows, filter_groups, increments):
        """Snap to lab increments, drop rows violating the given cardinality
        groups, and collapse exact duplicates (grid collisions)."""
        rows = [round_to_increments(spec, r, increments) for r in rows]
        if filter_groups:
            rows = [r for r in rows if row_cardinality_ok(spec, r, filter_groups)]
        seen: set[tuple[float | str, ...]] = set()
        out: list[dict[str, float | str]] = []
        for r in rows:
            key = tuple(r[k] for k in spec.predictor_names)
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    pool_rows = sample_feasible_points(spec, n_samples, seed=seed, method=pool_method)
    if rounding_increments:
        pool_rows = _snap_dedupe(pool_rows, spec.effective_cardinality_groups, rounding_increments)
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
        obs_dists = np.linalg.norm(Xs_obs[:, None, :] - Xs_obs[None, :, :], axis=2)
        np.fill_diagonal(obs_dists, np.inf)
        nn = float(np.median(obs_dists.min(axis=1)))
        for frac in (1.0, 0.5, 0.25):
            candidate = frac * nn
            if ((dists > candidate) & ~used).any():
                min_dist = candidate
                break

    def _predict_all(j: int, X: np.ndarray = X_pool) -> dict[str, tuple[float, float]]:
        predicted = {}
        for rname, m in models.items():
            pm, ps = m.predict(X[j : j + 1])
            predicted[rname] = (float(pm[0]), float(ps[0]))
        return predicted

    def _pick(scores: np.ndarray) -> int | None:
        eligible = ~used & (dists > min_dist if len(X_obs_enc) else True)
        if not eligible.any():  # pool exhausted near data; relax distance filter
            eligible = ~used
        s = np.where(eligible, scores, -np.inf)
        return int(np.argmax(s))

    candidates: list[Candidate] = []
    f_best_picks: list[float] = []  # EI reference level at each optimal pick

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
            f_best_picks.append(f_best)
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

    if refine_top_k > 0 and candidates:
        candidates = _refine_optimal(
            candidates,
            spec,
            models,
            encoding,
            target,
            single_objective,
            optimize_responses,
            f_best_picks,
            refine_top_k,
        )

    if n_explore > 0:
        # Two-pool semantics: when sparsity_explore is False and a sparsity
        # budget is set, exploratory picks ignore the budget (dense exploration)
        # and are drawn from their own pool; user-defined cardinality groups,
        # rounding increments and profile constraints still apply.  When True
        # (or no budget exists), exploratory picks draw from the main pool and
        # honor every effective group.
        if spec.sparsity_explore or spec.sparsity_budget is None:
            e_rows, e_X, e_used = pool_rows, X_pool, used
        else:
            e_rows = sample_feasible_points(
                spec, n_samples, seed=seed + 1, method=pool_method, groups=spec.cardinality_groups
            )
            if rounding_increments:
                e_rows = _snap_dedupe(e_rows, spec.cardinality_groups, rounding_increments)
            if profile is not None:
                from formulab.constraints import apply_constraints

                preds_e: dict[str, np.ndarray] = {}
                for rname, m in models.items():
                    pm, _ = m.predict(encoding.encode_batch(e_rows))
                    preds_e[rname] = pm
                e_rows = apply_constraints(profile, e_rows, spec=spec, predictions=preds_e)
            e_X = encoding.encode_batch(e_rows)
            e_used = np.zeros(len(e_rows), dtype=bool)
        Xs_e = (e_X - X_obs_enc.mean(axis=0)) / ranges if len(X_obs_enc) else None
        if len(X_obs_enc):
            e_dists = np.linalg.norm(
                ((e_X - X_obs_enc.mean(axis=0)) / ranges)[:, None, :] - Xs_obs[None, :, :], axis=2
            ).min(axis=1)
        else:
            e_dists = np.full(len(e_rows), np.inf)
        # Exploratory picks chase normalized predictive uncertainty (UCB) and
        # stay at least min_dist away from every previously picked candidate.
        u = exploratory_score(optimize_responses, models, e_X, X_obs_enc=X_obs_enc)
        for i in range(n_explore):
            eligible = ~e_used & (e_dists > min_dist if len(X_obs_enc) else True)
            if not eligible.any():
                eligible = ~e_used
            s = np.where(eligible, u, -np.inf)
            j = int(np.argmax(s))
            e_used[j] = True
            if Xs_e is not None and min_dist > 0:
                d = np.linalg.norm(Xs_e - Xs_e[j], axis=1)
                e_used |= d < min_dist
            candidates.append(
                Candidate(
                    run_id=f"{run_id_prefix}e{i + 1:03d}",
                    values=dict(e_rows[j]),
                    predicted=_predict_all(j, e_X),
                    score=float(u[j]),
                    kind="explore",
                )
            )
    return candidates


def _refine_optimal(
    candidates: list[Candidate],
    spec: StudySpec,
    models: Mapping[str, SurrogateModel],
    encoding: Encoding,
    target: str | None,
    single_objective: bool,
    optimize_responses: list,
    f_best_picks: list[float],
    refine_top_k: int,
) -> list[Candidate]:
    """L-BFGS-B polish of the top-scoring optimal candidates (Phase 4.5).

    Refinement runs in the unit box: continuous predictors are parameterized as
    ``lo + u * (hi - lo)`` with ``u`` in [0, 1]; sum-group caps enter as linear
    constraints ``w·u <= cap - Σ lo`` (quadratic penalty inside lbfgs_refine).
    Categorical levels are held fixed — they are discrete and have no gradient.

    Polish-only guarantee: a refined candidate replaces its start only when its
    recomputed acquisition score is no worse, so refinement can never lower the
    best score the selection step achieved. The sampling pool stays the global
    explorer; refinement only ever moves picks off the grid toward local optima.

    Cardinality preservation: parked (off-value) group members are frozen at
    their start via degenerate bounds, and any refined pick that violates the
    effective groups falls back to its compliant start.
    """
    from formulab.acquisition import composite_desirability
    from formulab.refine import lbfgs_refine

    cont = spec.continuous_names
    d = len(cont)
    if d == 0 or not candidates or refine_top_k <= 0:
        return candidates
    lo = np.array([float(spec.predictor(nm).min) for nm in cont])
    hi = np.array([float(spec.predictor(nm).max) for nm in cont])
    spans = hi - lo
    idx = {nm: i for i, nm in enumerate(cont)}
    eff = spec.effective_cardinality_groups
    grouped = {m for g in eff for m in g.members}
    # Off-values for the continuous predictors (parked location); the
    # freeze mask below only ever looks up names from `cont`.
    off_of = {
        p.name: float(p.off_value) if p.off_value is not None else float(p.min)
        for p in spec.predictors
        if not isinstance(p, CategoricalSpec)
    }

    k = min(refine_top_k, len(candidates))
    order = sorted(range(len(candidates)), key=lambda i: -candidates[i].score)[:k]

    # Sum-group caps in unit-box coordinates:
    #   Σ_j (lo_j + u_j·span_j) ≤ cap  ⇔  Σ_j u_j·span_j ≤ cap − Σ_j lo_j
    linear_le: list[tuple[np.ndarray, float]] = []
    for g in spec.sum_groups:
        w = np.zeros(d)
        base = 0.0
        for m in g.members:
            w[idx[m]] = spans[idx[m]]
            base += float(lo[idx[m]])
        linear_le.append((w, float(g.cap) - base))

    sign = 1.0
    if single_objective:
        sign = -1.0 if spec.response(target).direction == "minimize" else 1.0

    out = list(candidates)
    for i in order:
        c = out[i]
        cat_fixed = {nm: c.values[nm] for nm in spec.categorical_names}
        f_best_i = f_best_picks[i] if single_objective else 0.0

        def obj(U, _cat=cat_fixed, _fb=f_best_i):
            Ua = np.atleast_2d(np.asarray(U, dtype=float))
            rows: list[dict[str, float | str]] = []
            for row in Ua:
                r: dict[str, float | str] = dict(_cat)
                for jj, nm in enumerate(cont):
                    r[nm] = float(lo[jj] + row[jj] * spans[jj])
                rows.append(r)
            X = encoding.encode_batch(rows)
            if single_objective:
                means, stds = models[target].predict(X)
                return expected_improvement(sign * means, stds, _fb)
            return composite_desirability(optimize_responses, models, X)

        u0 = np.zeros(d)
        for jj, nm in enumerate(cont):
            if spans[jj] > 0.0:
                u0[jj] = (float(c.values[nm]) - lo[jj]) / spans[jj]
        u0 = np.clip(u0, 0.0, 1.0)
        # Freeze parked (off-value) group members: degenerate bounds pin them
        # exactly at their start so the active set survives refinement.
        freeze_row = np.zeros(d, dtype=bool)
        for jj, nm in enumerate(cont):
            if nm in grouped and abs(float(c.values[nm]) - off_of[nm]) <= 1e-9:
                freeze_row[jj] = True
        U_ref = lbfgs_refine(
            obj, u0[None, :], linear_le=linear_le or None, freeze=freeze_row
        )[0]

        new_vals: dict[str, float | str] = dict(cat_fixed)
        for jj, nm in enumerate(cont):
            # Clip the decode: lo + u*(hi-lo) at u==1.0 does not reproduce hi
            # exactly in float64 (e.g. 46.807 + (234.821-46.807) =
            # 234.82100000000003), which would violate the Dataset bounds
            # contract. Refined values must stay within [min, max].
            new_vals[nm] = float(np.clip(lo[jj] + U_ref[jj] * spans[jj], lo[jj], hi[jj]))
        X_new = encoding.encode_batch([new_vals])
        if single_objective:
            means, stds = models[target].predict(X_new)
            new_score = float(expected_improvement(sign * means, stds, f_best_i)[0])
        else:
            new_score = float(composite_desirability(optimize_responses, models, X_new)[0])
        # Cardinality post-check: refinement can still deactivate an ACTIVE
        # coordinate by driving it onto its off-value (count drops below
        # min_active); a violating pick falls back to its compliant start.
        card_ok = row_cardinality_ok(spec, new_vals, eff)
        if card_ok and new_score >= c.score - 1e-9:
            predicted: dict[str, tuple[float, float]] = {}
            for rname, m in models.items():
                pm, ps = m.predict(X_new)
                predicted[rname] = (float(pm[0]), float(ps[0]))
            out[i] = Candidate(
                run_id=c.run_id,
                values=new_vals,
                predicted=predicted,
                score=new_score,
                kind="optimal",
            )
    return out
