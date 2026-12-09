"""Cardinality constraint machinery: joint feasibility + active-set sampling.

The active-set feasibility problem — does there exist z ∈ {0,1}^d such that
min_active ≤ Σ_{p∈g} z_p ≤ max_active for every cardinality group g — is a
small 0-1 integer program, solved exactly with scipy's HiGHS-backed MILP.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from formulab.spec import CardinalityGroup, CategoricalSpec, StudySpec


def cardinality_feasible(spec: StudySpec) -> bool:
    """True iff some active-set assignment satisfies every effective group.

    Single-level categorical predictors can never be "active" (their only level
    is also their off-value), so their coordinates are forced to 0 — that is
    what makes e.g. "exactly 2 active of {single-level-cat, b}" infeasible.
    """
    groups = spec.effective_cardinality_groups
    if not groups:
        return True
    d = len(spec.predictors)
    index = {name: i for i, name in enumerate(spec.predictor_names)}
    g_count = len(groups)
    a = np.zeros((g_count, d))
    lb = np.zeros(g_count)
    ub = np.zeros(g_count)
    for gi, g in enumerate(groups):
        for m in g.members:
            a[gi, index[m]] = 1.0
        lb[gi] = g.min_active if g.min_active is not None else 0
        ub[gi] = g.max_active if g.max_active is not None else len(g.members)
    lb_v = np.zeros(d)
    ub_v = np.ones(d)
    for p in spec.predictors:
        if isinstance(p, CategoricalSpec) and len(p.levels) == 1:
            ub_v[index[p.name]] = 0.0
    res = milp(
        c=np.zeros(d),
        constraints=LinearConstraint(a, lb=lb, ub=ub),
        integrality=np.ones(d),
        bounds=Bounds(lb_v, ub_v),
    )
    return bool(res.success)


def sample_active_sets(groups, d, rng, n, forced_zero=frozenset()):
    """Sample ``n`` binary active-set vectors satisfying group bounds.

    ``groups`` is a sequence of ``(members, min_active, max_active)`` where
    ``members`` is a sequence of coordinate indices in ``[0, d)`` and the
    bounds are inclusive counts of active coordinates (``None`` = unbounded
    on that side). Sequential sampling assigns coordinates one at a time in
    random order, keeping only values that leave every group's bounds still
    satisfiable; a dead end restarts the whole vector. ``forced_zero`` holds
    coordinates that must stay inactive (single-level categorical predictors
    can never differ from their off-value). Deterministic per ``rng`` seed.
    """
    if n <= 0:
        return []
    gl = [(tuple(members), lo, hi) for members, lo, hi in groups]
    results = []
    attempts = 0
    max_attempts = n * 100 + 1000
    while len(results) < n and attempts < max_attempts:
        attempts += 1
        z = _sample_one_active_set(gl, d, rng, forced_zero)
        if z is not None:
            results.append(z)
    if len(results) < n:
        raise RuntimeError(
            f"could not sample {n} active sets satisfying the cardinality "
            f"groups (constraints jointly infeasible?)"
        )
    return results


def _sample_one_active_set(gl, d, rng, forced_zero):
    """One active-set vector via sequential assignment; None on dead end."""
    z = np.full(d, -1, dtype=np.int8)
    for j in forced_zero:
        if 0 <= j < d:
            z[j] = 0
    for j in rng.permutation(d):
        if z[j] != -1:
            continue
        feasible = []
        for v in (0, 1):
            z[j] = v
            if _bounds_satisfiable(gl, z):
                feasible.append(v)
        if not feasible:
            return None
        z[j] = feasible[0] if len(feasible) == 1 else int(rng.integers(2))
    return z


def _bounds_satisfiable(gl, z):
    """True iff every group's bounds can still be met by some completion."""
    for members, lo, hi in gl:
        active = 0
        unassigned = 0
        for j in members:
            v = z[j]
            if v == 1:
                active += 1
            elif v == -1:
                unassigned += 1
        if lo is not None and active + unassigned < lo:
            return False
        if hi is not None and active > hi:
            return False
    return True

def row_cardinality_ok(
    spec: StudySpec,
    row: dict[str, float | str],
    groups: tuple[CardinalityGroup, ...],
) -> bool:
    """True iff ``row``'s active-set satisfies every group's bounds.

    A coordinate counts as active when its value differs from the predictor's
    off-value (default: min for continuous, first level for categorical).
    Used to drop pool rows whose values moved off the constraint geometry
    after rounding snapped them to lab increments.
    """
    if not groups:
        return True
    for g in groups:
        count = 0
        for m in g.members:
            p = spec.predictor(m)
            if isinstance(p, CategoricalSpec):
                off = p.off_value if p.off_value is not None else p.levels[0]
                if str(row[m]) != off:
                    count += 1
            else:
                off = p.off_value if p.off_value is not None else p.min
                if abs(float(row[m]) - off) > 1e-9:
                    count += 1
        if g.min_active is not None and count < g.min_active:
            return False
        if g.max_active is not None and count > g.max_active:
            return False
    return True
