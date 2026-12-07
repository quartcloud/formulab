"""Convergence signals over a study's iteration history (FR-11, G8).

Iteration records are plain dicts (the lines of ``iterations.jsonl``); the
direction-aware numbers inside them (``best_observed``, ``predicted_improvement``,
``interval_width``) are computed by the caller — the CLI, which knows the
spec.  This module only aggregates: current state, the per-iteration trajectory,
and the stability flag (best-observed vector unchanged for ``patience``
consecutive transitions).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceReport:
    n_iterations: int
    best_observed: dict  # last record's direction-aware best observed values
    predicted_improvement: dict  # last record's predicted room (positive = room left)
    interval_width: dict  # last record's prediction-interval width at the optimum
    stable: bool  # best-observed vector unchanged >= patience transitions
    stable_for: int  # trailing run of unchanged transitions
    trajectory: list  # per-iteration best_observed dicts, oldest first


def _vector(record: dict) -> tuple:
    return tuple(sorted(record.get("best_observed", {}).items()))


def convergence_report(records: list[dict], patience: int = 3) -> ConvergenceReport:
    n = len(records)
    if n == 0:
        return ConvergenceReport(0, {}, {}, {}, False, 0, [])
    streak = 0
    for i in range(n - 1, 0, -1):
        if _vector(records[i]) == _vector(records[i - 1]):
            streak += 1
        else:
            break
    last = records[-1]
    return ConvergenceReport(
        n_iterations=n,
        best_observed=dict(last.get("best_observed", {})),
        predicted_improvement=dict(last.get("predicted_improvement", {})),
        interval_width=dict(last.get("interval_width", {})),
        stable=streak >= patience,
        stable_for=streak,
        trajectory=[dict(r.get("best_observed", {})) for r in records],
    )