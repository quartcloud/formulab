"""Per-request hard constraint profiles for candidate generation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ConstraintProfile:
    """Hard limits for one optimization request (optional per run).

    Predictor/group bounds filter the candidate pool directly; response
    floors/ceilings are checked against *predicted* values, so callers must
    pass ``predictions`` when those constraints are set.
    """

    name: str = ""
    predictor_min: dict[str, float] = field(default_factory=dict)
    predictor_max: dict[str, float] = field(default_factory=dict)
    group_max: dict[str, float] = field(default_factory=dict)
    response_min: dict[str, float] = field(default_factory=dict)
    response_max: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            raise ValueError("ConstraintProfile requires a non-empty name")


def apply_constraints(
    profile: ConstraintProfile,
    pool: list[dict[str, float | str]],
    spec=None,
    predictions: dict[str, np.ndarray] | None = None,
) -> list[dict[str, float | str]]:
    """Filter ``pool`` to points satisfying every constraint in ``profile``.

    Raises ValueError if a named predictor/group is unknown or the result
    would be empty (an impossible profile should fail loudly).
    """
    n = len(pool)
    mask = np.ones(n, dtype=bool)

    for name, lo in profile.predictor_min.items():
        if spec is not None and name not in {p.name for p in spec.predictors}:
            raise ValueError(f"unknown predictor {name!r} in constraint profile")
        mask &= np.array([float(p.get(name, 0.0)) >= lo - 1e-9 for p in pool])

    for name, hi in profile.predictor_max.items():
        if spec is not None and name not in {p.name for p in spec.predictors}:
            raise ValueError(f"unknown predictor {name!r} in constraint profile")
        mask &= np.array([float(p.get(name, 0.0)) <= hi + 1e-9 for p in pool])

    groups = {g.name: g for g in (spec.sum_groups if spec is not None else ())}
    for name, cap in profile.group_max.items():
        if name not in groups:
            raise ValueError(f"unknown sum group {name!r} in constraint profile")
        members = groups[name].members
        mask &= np.array([sum(float(p[m]) for m in members) <= cap + 1e-9 for p in pool])

    if predictions is not None:
        for name, lo in profile.response_min.items():
            if name not in predictions:
                raise ValueError(f"response constraint {name!r} needs its prediction array")
            mask &= np.asarray(predictions[name]) >= lo - 1e-9

        for name, hi in profile.response_max.items():
            if name not in predictions:
                raise ValueError(f"response constraint {name!r} needs its prediction array")
            mask &= np.asarray(predictions[name]) <= hi + 1e-9

    kept = [p for p, ok in zip(pool, mask) if ok]
    if not kept:
        raise ValueError(f"constraint profile {profile.name!r} leaves no feasible candidates")
    return kept
