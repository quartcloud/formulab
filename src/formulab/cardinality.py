"""Cardinality constraint machinery: joint feasibility + active-set sampling.

The active-set feasibility problem — does there exist z ∈ {0,1}^d such that
min_active ≤ Σ_{p∈g} z_p ≤ max_active for every cardinality group g — is a
small 0-1 integer program, solved exactly with scipy's HiGHS-backed MILP.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from formulab.spec import CategoricalSpec, StudySpec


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