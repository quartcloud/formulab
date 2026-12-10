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
    """Pairwise-complete Pearson correlation matrix.

    Each pair (i, j) is computed over the rows where both columns are
    finite (pandas ``.corr()`` semantics): NaN response cells from failed
    runs drop out per-pair instead of poisoning the whole matrix. Pairs
    with fewer than two complete observations, and zero-variance columns,
    are neutral zeros.
    """
    k = X.shape[1]
    R = np.zeros((k, k))
    finite = np.isfinite(X)
    for i in range(k):
        for j in range(i, k):
            mask = finite[:, i] & finite[:, j]
            n = int(mask.sum())
            if n < 2:
                continue
            xi, xj = X[mask, i], X[mask, j]
            si, sj = xi.std(), xj.std()
            if si > 0 and sj > 0:
                r = float((xi - xi.mean()) @ (xj - xj.mean())) / (n * si * sj)
                R[i, j] = r
                R[j, i] = r
    return R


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
