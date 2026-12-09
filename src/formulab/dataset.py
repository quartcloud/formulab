"""Experimental runs and validation against a StudySpec."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from formulab.cardinality import row_cardinality_ok
from formulab.spec import CategoricalSpec, StudySpec


@dataclass(frozen=True)
class Run:
    run_id: str
    values: dict[str, float | str]  # predictor name -> value (str for categoricals)
    responses: dict[str, float | None] = field(default_factory=dict)
    status: str = "completed"  # completed | failed | pending

    def has_response_data(self) -> bool:
        return any(v is not None and not (isinstance(v, float) and math.isnan(v))
                   for v in self.responses.values())


def validate_run(spec: StudySpec, run: Run) -> None:
    """Raise ValueError if a run violates the study spec (unknown/missing
    predictors, bounds, categorical levels, sum-group caps, cardinality
    groups, completed-requires-response-data).  Shared by Dataset.add_run
    and the study store."""
    pnames = set(spec.predictor_names)
    unknown = [k for k in run.values if k not in pnames]
    if unknown:
        raise ValueError(f"unknown predictor(s) in run {run.run_id}: {unknown}")
    missing = [n for n in spec.predictor_names if n not in run.values]
    if missing:
        raise ValueError(f"missing predictor value(s) in run {run.run_id}: {missing}")

    for name, value in run.values.items():
        p = spec.predictor(name)
        if isinstance(p, CategoricalSpec):
            if not (isinstance(value, str) and value in p.levels):
                raise ValueError(
                    f"predictor {name!r} has invalid level in run {run.run_id}: "
                    f"{value!r} not in {list(p.levels)}"
                )
        elif not (p.min <= float(value) <= p.max):
            raise ValueError(
                f"predictor {name!r} out of bounds in run {run.run_id}: "
                f"{value} not in [{p.min}, {p.max}]"
            )

    for g in spec.sum_groups:
        total = sum(run.values[m] for m in g.members)
        if total > g.cap + 1e-9:
            raise ValueError(
                f"sum group {g.name!r} violated in run {run.run_id}: "
                f"{total:.6g} exceeds cap {g.cap}"
            )

    # Pending runs are system-generated proposals (audit trail), not
    # observations: with sparsity_explore=False, dense explore proposals
    # legitimately violate the budget group, so the gate exempts them.
    # Observed data (completed/failed) stays hard-gated.
    eff = spec.effective_cardinality_groups
    if eff and run.status != "pending" and not row_cardinality_ok(spec, run.values, eff):
        raise ValueError(f"cardinality constraints violated in run {run.run_id}")

    if run.status == "completed" and not run.has_response_data():
        raise ValueError(
            f"completed run {run.run_id} has no response data; "
            f"use status='failed' for failed runs"
        )


class Dataset:
    """Ordered collection of runs validated against a StudySpec."""

    def __init__(self, spec: StudySpec):
        self.spec = spec
        self._runs: list[Run] = []

    @property
    def runs(self) -> tuple[Run, ...]:
        return tuple(self._runs)

    def add_run(self, run: Run) -> None:
        if any(r.run_id == run.run_id for r in self._runs):
            raise ValueError(f"duplicate run id {run.run_id!r}")
        validate_run(self.spec, run)
        self._runs.append(run)

    def to_frame(self) -> pd.DataFrame:
        columns = [*self.spec.predictor_names, *self.spec.response_names]
        rows = []
        for run in self._runs:
            row = {name: run.values[name] for name in self.spec.predictor_names}
            for rname in self.spec.response_names:
                v = run.responses.get(rname)
                row[rname] = float("nan") if v is None else v
            rows.append(row)
        return pd.DataFrame(
            rows, index=pd.Index([r.run_id for r in self._runs], name="run_id"), columns=columns
        )

    def training_frame(self) -> pd.DataFrame:
        """Rows with at least one non-NaN response value (failed runs excluded)."""
        frame = self.to_frame()
        resp_cols = list(self.spec.response_names)
        mask = frame[resp_cols].notna().any(axis=1)
        return frame[mask]
