"""CSV import/export for datasets."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from formulab.dataset import Dataset, Run


def save_dataset(dataset: Dataset, path: str | Path) -> None:
    frame = dataset.to_frame().reset_index()
    frame.to_csv(path, index=False)


def load_runs(spec, path: str | Path) -> list[Run]:
    """Load runs from CSV and validate each against the study spec.

    Missing response cells become ``None`` (not NaN). Raises ValueError on any
    validation failure with the offending run id in the message context.
    """
    frame = pd.read_csv(path)
    if "run_id" not in frame.columns:
        raise ValueError("CSV must include a 'run_id' column")

    missing_cols = [n for n in spec.predictor_names if n not in frame.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing predictor column(s): {missing_cols}")

    runs: list[Run] = []
    cat_names = set(spec.categorical_names)
    for _, row in frame.iterrows():
        run_id = str(row["run_id"])
        values: dict[str, float | str] = {}
        for name in spec.predictor_names:
            if name in cat_names:
                values[name] = str(row[name])
            else:
                values[name] = float(row[name])
        responses: dict[str, float | None] = {}
        for rname in spec.response_names:
            v = row.get(rname)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                responses[rname] = None
            else:
                responses[rname] = float(v)
        runs.append(Run(run_id=run_id, values=values, responses=responses))

    # Validate through the same path as manual entry.
    check = Dataset(spec)
    for run in runs:
        try:
            check.add_run(run)
        except ValueError as exc:
            raise ValueError(f"run {run.run_id}: {exc}") from exc
    return runs
