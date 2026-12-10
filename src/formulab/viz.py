"""M5 visualization math — pure computation over study data.

Rendering (Streamlit pages, matplotlib figures) lives in webapp.py; everything
here is headless and testable without a UI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from formulab.spec import CategoricalSpec, StudySpec


def _ordinal_indices(spec: StudySpec) -> dict[str, dict[str, int]]:
    """name -> {level: index} for ordinal categorical predictors (0..k-1)."""
    return {
        p.name: {level: i for i, level in enumerate(p.levels)}
        for p in spec.predictors
        if isinstance(p, CategoricalSpec) and p.ordered
    }


def _pearson_matrix(X: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix; zero-variance columns are neutral (0).

    Pearson r is scale-invariant, so standardizing each column and taking
    ``Z.T @ Z / n`` yields exact correlations; columns with zero variance
    contribute nothing (their standardized values are all 0).
    """
    n = X.shape[0]
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    Z = np.zeros_like(X)
    ok = sd > 0
    Z[:, ok] = (X[:, ok] - mu[ok]) / sd[ok]
    return Z.T @ Z / n


def correlation_matrix(spec: StudySpec, frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Pearson r matrix for the study's correlatable variables.

    Returns ``(names, R)``: ``names`` lists included variables in order
    (predictors in spec order, then responses) and ``R`` is the symmetric
    Pearson correlation matrix aligned to ``names``.

    Unordered categorical predictors are excluded entirely (Chris,
    2026-12-09); ordinal levels encode 0..k-1 and stay in the matrix.
    """
    names = [
        p.name
        for p in spec.predictors
        if not (isinstance(p, CategoricalSpec) and not p.ordered)
    ]
    names += list(spec.response_names)
    ordinal = _ordinal_indices(spec)
    columns = []
    for name in names:
        col = frame[name].to_numpy()
        if name in ordinal:
            index = ordinal[name]
            col = np.array([index[v] for v in col], dtype=float)
        else:
            col = col.astype(float)
        columns.append(col)
    X = np.column_stack(columns)
    return names, _pearson_matrix(X)
